"""
Module: rag_reasoning.py
Description: Core RAG reasoning engine with LangGraph-based multi-round reasoning.
"""

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import numpy as np
import requests

# Configure logger
handler = RotatingFileHandler('app.log', maxBytes=10 * 1024 * 1024, backupCount=5)
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.addHandler(handler)

# 导入LangGraph和相关模块
try:
    from langgraph.graph import StateGraph, START, END
    from langgraph.types import RunnableConfig
    from langgraph.checkpoint.memory import MemorySaver
    # from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_chroma import Chroma
    from langchain_community.document_loaders import TextLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False
    logger.warning("LangGraph or ChromaDB not installed. Using fallback implementation.")

try:
    from api.vector_db import PatientVectorDB
    from api.similarity_retrieval import MultiModalSimilarityRetriever
    from api.llm_integration import LLMProvider
    from api.medical_terminology_validator import MedicalTerminologyValidator
    from api.secondary_retrieval import SecondaryRetrievalTool
    from api.rerankers import CrossEncoderReranker
    from api.prompts.medical_prompts import (
        RAG_WITH_IMAGE_FEATURES_PROMPT,
        RAG_WITH_IMAGE_FEATURES_COT_PROMPT,
        GASTRIC_CANCER_ULTRASOUND_TNM_PROMPT,
        RAG_WITH_CONTRASTIVE_COT_PROMPT_V2
    )
    from api.prompts.medical_prompts_fixed import RAG_WITH_CONTRASTIVE_COT_PROMPT_V3
except ImportError:
    from vector_db import PatientVectorDB
    from similarity_retrieval import MultiModalSimilarityRetriever
    from llm_integration import LLMProvider
    from medical_terminology_validator import MedicalTerminologyValidator
    from secondary_retrieval import SecondaryRetrievalTool
    from rerankers import CrossEncoderReranker
    from prompts.medical_prompts import (
        RAG_WITH_IMAGE_FEATURES_PROMPT,
        RAG_WITH_IMAGE_FEATURES_COT_PROMPT,
        RAG_WITH_CONTRASTIVE_COT_PROMPT_V2
    )
    from prompts.medical_prompts_fixed import RAG_WITH_CONTRASTIVE_COT_PROMPT_V3
from rank_bm25 import BM25Okapi

try:
    from api.utils import cosine_distance
except ImportError:
    from utils import cosine_distance



# 解码映射表（与 vector_db.py 编码映射保持一致）
SEX_DECODE = {0: "女", 1: "男"}
LOCATION_DECODE = {0: "贲门、胃底", 1: "胃体/胃角", 2: "胃窦/幽门", 3: "多发部位"}
DIFF_DECODE = {1: "高分化", 2: "中分化", 3: "中-低分化", 4: "低分化", 5: "不确定"}
LAUREN_DECODE = {1: "肠型", 2: "弥漫型", 3: "混合型", 4: "不确定"}
# 为与 rule_based_filtering.py 的简化分期保持一致：
# - T4a/T4b 统一折叠为 T4
# - N3a/N3b 统一折叠为 N3
# - 兼容可能出现的 N4（远处淋巴结）
T_STAGE_DECODE = {0: "T0", 1: "T1", 2: "T2", 3: "T3", 4: "T4", 5: "T4"}
N_STAGE_DECODE = {0: "N0", 1: "N1", 2: "N2", 3: "N3", 4: "N3", 5: "N4"}
M_STAGE_DECODE = {0: "M0", 1: "M1"}
PSTAGE_DECODE = {0: "未确定", 1: "I", 2: "II", 3: "III", 4: "IV"}


def _normalize_ollama_host(base_url: str) -> str:
    """
    将可能的 OpenAI 兼容 base_url（例如 http://localhost:11434/v1）
    规范化为 Ollama 主机地址（例如 http://localhost:11434）。
    """
    if not base_url:
        return "http://localhost:11434"

    try:
        parsed = urlparse(base_url)
        if parsed.scheme and parsed.netloc:
            return f"{parsed.scheme}://{parsed.netloc}"
    except Exception:
        pass

    # 兜底：若传入不含 scheme，则直接返回默认
    return "http://localhost:11434"


_OLLAMA_HEALTH_CACHE: dict = {"ok": None, "ts": 0.0}


def _ollama_is_healthy(*, timeout_s: float = 1.0, cache_ttl_s: float = 10.0) -> bool:
    """Fast health-check for local Ollama server.

    We use a short timeout and cache the result to avoid repeated blocking calls.
    """
    now = time.time()
    ok = _OLLAMA_HEALTH_CACHE.get("ok")
    ts = float(_OLLAMA_HEALTH_CACHE.get("ts") or 0.0)
    if ok is not None and (now - ts) < cache_ttl_s:
        return bool(ok)

    ollama_host = _normalize_ollama_host(os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"))
    url = f"{ollama_host}/api/tags"
    try:
        # Use a short, non-blocking timeout: (connect, read)
        resp = requests.get(url, timeout=(min(timeout_s, 1.0), timeout_s))
        healthy = resp.status_code == 200
    except Exception:
        healthy = False

    _OLLAMA_HEALTH_CACHE["ok"] = healthy
    _OLLAMA_HEALTH_CACHE["ts"] = now
    return healthy


def _count_tokens_with_ollama(prompt: str, model: str, *, timeout_s: int = 60) -> int:
    """
    使用 Ollama 原生 /api/generate 统计 prompt token 数。
    参考 temp.py：通过 num_predict=0 只进行 prompt_eval，不生成输出。
    """
    if os.getenv("RAG_DISABLE_OLLAMA_TOKEN_COUNT", "false").strip().lower() in ("1", "true", "yes", "y", "on"):
        raise RuntimeError("ollama token count disabled by RAG_DISABLE_OLLAMA_TOKEN_COUNT")

    ollama_host = _normalize_ollama_host(os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"))
    url = f"{ollama_host}/api/generate"
    keep_alive = os.getenv("RAG_OLLAMA_KEEP_ALIVE", "30m")
    data = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "keep_alive": keep_alive,
        "options": {
            "num_predict": 0,
            "temperature": 0.0,
        },
    }
    # Use (connect, read) timeout tuple to fail fast on connection issues.
    connect_timeout = float(os.getenv("RAG_OLLAMA_TOKEN_COUNT_CONNECT_TIMEOUT_S", "2.0"))
    # 记录开始时间
    start_time = time.time()
    
    response = requests.post(url, json=data, timeout=(connect_timeout, timeout_s))
    response.raise_for_status()
    result = response.json()

    # 记录结束时间
    end_time = time.time()
    # 计算耗时（转换为秒）
    elapsed_s = end_time - start_time
    # 通过 logger 输出耗时
    logger.info(f"Token Counting Function execution took {elapsed_s:.3f} s")
    # Ollama 返回字段：prompt_eval_count
    return int(result.get("prompt_eval_count", 0) or 0)


def _truncate_prefix_to_token_limit(
    text: str,
    *,
    token_limit: int,
    count_tokens,
    suffix: str = "...",
    max_iters: int = 24,
) -> str:
    """
    将文本按“token预算”截断（保留前缀），并追加 suffix。
    注意：截断过程使用 token 计数作为约束（而非字符计数），以避免中文字符统计偏差。
    """
    if token_limit <= 0:
        return suffix

    # 二分查找最大前缀长度，使得 tokens(prefix+suffix) <= token_limit
    lo = 0
    hi = len(text)
    cache: Dict[int, int] = {}

    def tokens_for(n_chars: int) -> int:
        if n_chars in cache:
            return cache[n_chars]
        token_count = count_tokens(text[:n_chars] + suffix)
        cache[n_chars] = token_count
        return token_count

    # 快速路径：无需截断
    if tokens_for(len(text)) <= token_limit:
        return text

    iters = 0
    while lo < hi and iters < max_iters:
        iters += 1
        mid = (lo + hi + 1) // 2
        if tokens_for(mid) <= token_limit:
            lo = mid
        else:
            hi = mid - 1

    truncated = text[:lo] + suffix
    return truncated


def _strip_think_blocks(text: str) -> str:
    """
    清除 deepseek-r1 等推理模型返回的 <think>...</think> 块。
    这些块包含模型的内部推理过程，会干扰 JSON 提取。
    """
    if not text:
        return ""
    # 移除 <think>...</think> 块（含多行内容）
    cleaned = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    cleaned = cleaned.strip()
    # 某些本地/推理模型可能只输出 <think> 块而不输出最终答案；
    # 若清理后为空，则返回原始内容，避免被误判为“空响应”。
    if not cleaned:
        return text.strip()
    return cleaned


def _safe_decode(value, decode_map: dict, default: str = "未知") -> str:
    """
    安全解码函数：处理类型转换和缺失值
    
    Args:
        value: 要解码的值（可能是int、float、str、None）
        decode_map: 解码映射表
        default: 解码失败时的默认值
    
    Returns:
        解码后的字符串
    """
    if value is None:
        return default
    
    try:
        # 尝试转换为整数
        value_int = int(value)
        return decode_map.get(value_int, default)
    except (ValueError, TypeError):
        return default
    
def _clean_pathology(text: str) -> str:
    """
    清理病理文本中的中文双引号，替换为空格，以避免JSON解析错误。

    Args:
        text: 病理文本

    Returns:
        清理后的病理文本
    """
    if not text:
        return "无"
    # 替换中文双引号为空格
    cleaned = text.replace('“', ' ').replace('”', ' ')
    return cleaned


def _format_image_features_for_prompt(patient_info: dict) -> str:
    """
    将患者的图像特征格式化为 prompt 中可用的结构化字符串。

    Args:
        patient_info: 包含图像特征的患者信息字典

    Returns:
        格式化后的图像特征字符串
    """
    has_morphology = 'morphology' in patient_info and patient_info['morphology'] is not None
    has_physical = 'physical' in patient_info and patient_info['physical'] is not None
    has_texture = 'texture' in patient_info and patient_info['texture'] is not None

    if not has_morphology and not has_physical and not has_texture:
        return "无可用的超声图像特征数据。"

    image_section = "## 超声图像特征数据\n\n"

    # 形态学特征 - [aspect_ratio, circularity, irregularity, solidity, size_norm]
    if has_morphology:
        morphology = patient_info['morphology']
        if isinstance(morphology, (list, tuple)) and len(morphology) >= 5:
            image_section += "### 1. 形态学特征 (Morphology Features)\n"
            image_section += f"- **aspect_ratio** (宽高比): {morphology[0]:.4f}\n"
            image_section += f"- **circularity** (圆形度): {morphology[1]:.4f}\n"
            image_section += f"- **irregularity** (不规则度): {morphology[2]:.4f}\n"
            image_section += f"- **solidity** (坚实度): {morphology[3]:.4f}\n"
            image_section += f"- **size_norm** (归一化尺寸): {morphology[4]:.4f}\n\n"
        elif isinstance(morphology, dict):
            image_section += "### 1. 形态学特征 (Morphology Features)\n"
            for key, value in morphology.items():
                if isinstance(value, (int, float)):
                    image_section += f"- **{key}**: {value:.4f}\n"
                else:
                    image_section += f"- **{key}**: {value}\n"
            image_section += "\n"

    # 物理特征 - [echo_category, echo_diff, inside_mean, length, thickness]
    if has_physical:
        physical = patient_info['physical']
        if isinstance(physical, (list, tuple)) and len(physical) >= 5:
            image_section += "### 2. 物理特征 (Physical Features)\n"
            image_section += f"- **echo_category** (回声类别): {physical[0]}\n"
            image_section += f"- **echo_diff** (回声差异): {physical[1]:.4f}\n"
            image_section += f"- **inside_mean** (内部均值): {physical[2]:.4f}\n"
            image_section += f"- **length** (肿瘤长度): {physical[3]:.4f}\n"
            image_section += f"- **thickness** (肿瘤厚度 - **关键指标**): {physical[4]:.4f}\n\n"
        elif isinstance(physical, dict):
            image_section += "### 2. 物理特征 (Physical Features)\n"
            for key, value in physical.items():
                if isinstance(value, (int, float)):
                    image_section += f"- **{key}**: {value:.4f}\n"
                else:
                    image_section += f"- **{key}**: {value}\n"
            image_section += "\n"

    # 纹理特征 - [mean, variance, entropy, contrast, correlation, energy]
    if has_texture:
        texture = patient_info['texture']
        if isinstance(texture, (list, tuple)) and len(texture) >= 6:
            image_section += "### 3. 纹理特征 (Texture Features)\n"
            image_section += f"- **mean** (像素均值): {texture[0]:.4f}\n"
            image_section += f"- **variance** (方差): {texture[1]:.4f}\n"
            image_section += f"- **entropy** (熵): {texture[2]:.4f}\n"
            image_section += f"- **contrast** (对比度 - **关键区分点**): {texture[3]:.6f}\n"
            image_section += f"- **correlation** (相关性): {texture[4]:.4f}\n"
            image_section += f"- **energy** (能量): {texture[5]:.4f}\n\n"
        elif isinstance(texture, dict):
            image_section += "### 3. 纹理特征 (Texture Features)\n"
            for key, value in texture.items():
                if isinstance(value, (int, float)):
                    image_section += f"- **{key}**: {value:.4f}\n"
                else:
                    image_section += f"- **{key}**: {value}\n"
            image_section += "\n"

    return image_section


def _build_patient_info_section(patient_info: dict) -> str:
    """
    构建患者信息部分的 prompt 字符串。

    Args:
        patient_info: 患者信息字典

    Returns:
        格式化后的患者信息字符串
    """
    patient_str = f"""**患者基本信息:**
- 性别: {_safe_decode(patient_info.get('sex'), SEX_DECODE)}
- 年龄: {patient_info.get('age', '未知')}岁
- 肿瘤大小: 长径{patient_info.get('tumor_length', '?')}cm × 厚径{patient_info.get('tumor_thickness', '?')}cm
- 位置: {_safe_decode(patient_info.get('location'), LOCATION_DECODE)}
- CEA: {'阳性' if patient_info.get('cea') == 1 else '阴性'}
- CA199: {'阳性' if patient_info.get('ca199') == 1 else '阴性'}
- 超声报告: {_clean_pathology(patient_info.get('ultrasound_report', '无'))}
"""
    return patient_str


@dataclass
class RAGReport:
    """RAG推理报告"""
    query_patient_id: str
    similar_cases: List[dict]
    rag_reasoning: str
    recommendation: dict
    confidence: float

@dataclass
class SessionState:
    """会话状态对象，用于存储记忆"""
    patient_info: dict
    similar_cases: List[dict]
    conversation_history: List[Any]
    retrieved_content: List[str]
    # rule_filtered_stages: Dict[str, List[str]]
    # remaining_questions: Optional[List[str]]
    current_confidence: float
    iteration_count: int
    max_iterations: int = 5  # 最大迭代次数
    confidence_threshold: float = 0.9  # 置信度阈值


def _normalize_bm25(scores: np.ndarray) -> np.ndarray:
    """将BM25分数归一化到 [0, 1]"""
    if scores.max() == scores.min():
        return np.zeros_like(scores)
    return (scores - scores.min()) / (scores.max() - scores.min())


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Backward-compatible wrapper for tests/legacy imports."""
    return float(cosine_distance(a, b))


def _clean_json(json_str: str) -> str:
    """清理JSON字符串，处理多余的逗号等格式问题"""
    import re
    
    # 处理对象中最后一个属性后的多余逗号
    json_str = re.sub(r',\s*}', '}', json_str)
    # 处理数组中最后一个元素后的多余逗号
    json_str = re.sub(r',\s*\]', ']', json_str)
    # 处理属性值中的未转义引号（简单处理）
    json_str = re.sub(r'"reasoning":\s*"([^"]*)"', lambda m: '"reasoning":"' + m.group(1).replace('"', '\\"') + '"', json_str)
    return json_str


def extract_recommendation(reasoning_text: str) -> dict:
    """从LLM推理文本中提取推荐结果。

    支持 deepseek-r1 等推理模型的 <think>...</think> 输出格式。
    使用多重策略提取 JSON：先清理思考块，再尝试多种匹配方式。
    """
    if not reasoning_text or not reasoning_text.strip():
        return {"raw_reasoning": "", "extraction_failed": True}

    # 检查是否是感谢信息或非诊断内容
    thanks_keywords = ["感谢", "谢谢", "指导", "指正", "理解", "价值", "细节", "今后", "诊断"]
    thanks_count = sum(1 for keyword in thanks_keywords if keyword in reasoning_text)
    if thanks_count >= 3:
        logger.warning("检测到感谢信息，JSON提取失败")
        logger.warning(f"原始推理文本: {reasoning_text}")
        return {"raw_reasoning": reasoning_text, "extraction_failed": True}
    
    # 第一步：清除 <think> 块，只保留实际回复内容
    cleaned = _strip_think_blocks(reasoning_text)

    if not cleaned:
        # 如果清除后为空（整个回复都在 <think> 块内），尝试从原文提取
        cleaned = reasoning_text
    
    # 清理可能的 ```json 标记
    cleaned = cleaned.replace('```json', '').replace('```', '').strip()

    # 第二步：尝试从清理后的文本中提取 JSON
    # 策略1：查找最后一个完整的 JSON 对象（通常是最终答案）
    json_candidates = list(re.finditer(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', cleaned))
    for match in reversed(json_candidates):
        try:
            json_str = match.group()
            # 清理JSON格式
            cleaned_json = _clean_json(json_str)
            result = json.loads(cleaned_json)
            # 验证是否包含预期的分期字段
            if any(k in result for k in ['recommended_t_stage', 'reasoning', 'confidence']):
                return result
        except json.JSONDecodeError as e:
            logger.warning(f"JSON解析错误: {e}")
            continue

    # 策略2：寻找从 { 到 } 的最大 JSON 块（贪婪匹配）
    try:
        start = cleaned.find('{')
        end = cleaned.rfind('}') + 1
        if start >= 0 and end > start:
            json_str = cleaned[start:end]
            # 清理JSON格式
            cleaned_json = _clean_json(json_str)
            result = json.loads(cleaned_json)
            return result
    except (json.JSONDecodeError, ValueError) as e:
        logger.warning(f"贪婪匹配JSON解析错误: {e}")
        pass

    # 策略3：如果上述都失败，尝试从原始文本（不清理）提取
    # 此时只查找 </think> 之后的内容
    think_end = reasoning_text.rfind('</think>')
    if think_end >= 0:
        after_think = reasoning_text[think_end + len('</think>'):].strip()
        # 清理可能的 ```json 标记
        after_think = after_think.replace('```json', '').replace('```', '').strip()
        try:
            start = after_think.find('{')
            end = after_think.rfind('}') + 1
            if start >= 0 and end > start:
                json_str = after_think[start:end]
                # 清理JSON格式
                cleaned_json = _clean_json(json_str)
                result = json.loads(cleaned_json)
                return result
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"Think后JSON解析错误: {e}")
            pass

    # 策略4：尝试提取简化的JSON结构，处理可能的格式问题
    try:
        # 查找包含关键字段的行
        lines = cleaned.split('\n')
        json_str = ''
        in_json = False
        for line in lines:
            line = line.strip()
            if '{' in line:
                in_json = True
            if in_json:
                json_str += line
                if '}' in line:
                    try:
                        # 清理JSON格式
                        cleaned_json = _clean_json(json_str)
                        result = json.loads(cleaned_json)
                        if any(k in result for k in ['recommended_t_stage', 'reasoning', 'confidence']):
                            return result
                    except json.JSONDecodeError as e:
                        logger.warning(f"逐行JSON解析错误: {e}")
                        continue
                    in_json = False
                    json_str = ''
    except Exception as e:
        logger.warning(f"策略4执行错误: {e}")
        pass

    # 策略5：尝试直接解析整个清理后的文本
    try:
        # 清理JSON格式
        cleaned_json = _clean_json(cleaned)
        result = json.loads(cleaned_json)
        if any(k in result for k in ['recommended_t_stage', 'reasoning', 'confidence']):
            return result
    except json.JSONDecodeError as e:
        logger.warning(f"直接解析JSON错误: {e}")
        pass

    logger.warning("JSON提取失败，返回原始推理文本")
    logger.warning(f"原始推理文本: {reasoning_text}")
    return {"raw_reasoning": cleaned, "extraction_failed": True}


def calculate_confidence(similar_cases: List[dict]) -> float:
    """基于相似病例的分期一致性计算置信度"""
    if not similar_cases:
        return 0.0

    t_stages = [c.get('t_stage', -1) for c in similar_cases if c.get('t_stage') is not None]
    if not t_stages:
        return 0.0

    # 众数占比作为置信度
    from collections import Counter
    counter = Counter(t_stages)
    most_common_count = counter.most_common(1)[0][1]
    return round(most_common_count / len(t_stages), 2)


class RAGReasoningEngine:
    """RAG推理引擎"""

    def __init__(self, clinical_data_path: str = None):
        self.vector_db = PatientVectorDB()
        # Multi-dimension similarity retrieval (vector/semantic/texture/morphology/physical)
        self.similarity_retriever = MultiModalSimilarityRetriever(vector_db=self.vector_db)
        # self.llm = LLMProvider('gemma3:12b')
        self.llm = LLMProvider('openai')
        self.medical_validator = MedicalTerminologyValidator()
        self.secondary_retrieval = SecondaryRetrievalTool(similarity_retriever=self.similarity_retriever)
        self._reranker: Optional[CrossEncoderReranker] = None
        self._query_text_cache: Dict[str, str] = {}

        api_dir = Path(__file__).parent
        project_root = api_dir.parent

        # 如果没有提供路径，使用动态计算的绝对路径
        if clinical_data_path is None:
            clinical_data_path = str(project_root / "gastric-scan-next" / "data" / "clinical_data.json")
        self.clinical_data_path = clinical_data_path
        
        # 数据保存路径
        self.data_dir = project_root / "data"
        self.data_dir.mkdir(exist_ok=True)
        
        # 初始化LangGraph和ChromaDB（如果可用）
        self.chroma_db = None
        self.langgraph_agent = None
        enable_langgraph = self._get_env_bool("RAG_ENABLE_LANGGRAPH", True)
        if LANGGRAPH_AVAILABLE and enable_langgraph:
            self._init_langgraph()

    def _get_env_bool(self, name: str, default: bool) -> bool:
        val = os.getenv(name)
        if val is None:
            return default
        return val.strip().lower() in ("1", "true", "yes", "y", "on")

    def _get_env_int(self, name: str, default: int) -> int:
        try:
            return int(os.getenv(name, str(default)))
        except Exception:
            return default

    def _get_env_float(self, name: str, default: float) -> float:
        try:
            return float(os.getenv(name, str(default)))
        except Exception:
            return default

    def _build_query_text_for_retrieval(self, query_patient: dict, *, use_structured_tokens: bool) -> str:
        """Build a retrieval query text used by BM25 and Cross-Encoder rerank."""
        patient_id = str(query_patient.get("patient_id", "") or "")
        if patient_id and patient_id in self._query_text_cache:
            return self._query_text_cache[patient_id]

        # IMPORTANT: retrieval text should not include pathology-derived fields (differentiation/lauren/pathology)
        # to avoid information leakage. Use ultrasound report instead.
        base = (
            f"患者 {query_patient.get('age', '')}岁 "
            f"{SEX_DECODE.get(query_patient.get('sex', 0), '')} "
            f"位置{LOCATION_DECODE.get(query_patient.get('location', 0), '')} "
            f"长径{query_patient.get('tumor_length', '')}cm "
            f"厚径{query_patient.get('tumor_thickness', '')}cm "
            f"CEA{'阳性' if query_patient.get('cea') == 1 else '阴性'} "
            f"CA199{'阳性' if query_patient.get('ca199') == 1 else '阴性'}"
        )

        ultrasound = str(query_patient.get("ultrasound_report", "") or "").strip()
        if ultrasound:
            base = f"{base} 超声报告:{ultrasound}"

        if patient_id:
            self._query_text_cache[patient_id] = base
        return base

    def _build_doc_text_for_rerank(self, candidate: dict, *, use_structured_tokens: bool) -> str:
        ultrasound = str(candidate.get("ultrasound_report", "") or "")
        meta = candidate.get("metadata", {}) or {}
        meta_text = (
            f"{SEX_DECODE.get(meta.get('sex', 0), '')} "
            f"{meta.get('age', '')}岁 "
            f"{LOCATION_DECODE.get(meta.get('location', 0), '')} "
            f"CEA{'阳性' if meta.get('cea') == 1 else '阴性'} "
            f"CA199{'阳性' if meta.get('ca199') == 1 else '阴性'}"
        )
        return f"{ultrasound} {meta_text}".strip()

    def _get_cross_encoder_reranker(self) -> CrossEncoderReranker:
        if self._reranker is None:
            self._reranker = CrossEncoderReranker()
        return self._reranker

    def _get_standard_stage_cases(self) -> tuple[dict, dict]:
        """
        获取标准分期锚点病例（方案二：对比性思维链）

        Returns:
            (standard_t1_case, standard_t3_case) 元组
        """
        standard_t1 = {
            "patient_id": "STANDARD_T1",
            "tumor_thickness": 0.4,
            "tumor_length": 2.0,
            "t_stage": "T1",
            "ultrasound_report": "胃体部小弯侧见一低回声肿块，大小约 2.0×0.4cm，边界清晰，形态规则，内部回声均匀。",
            "note": "典型 T1 早期胃癌"
        }

        standard_t3 = {
            "patient_id": "STANDARD_T3",
            "tumor_thickness": 2.8,
            "tumor_length": 5.5,
            "t_stage": "T3",
            "ultrasound_report": "胃角部见一低回声肿块，大小约 5.5×2.8cm，边界不清，形态不规则，呈蟹足样浸润，内部回声不均。",
            "note": "典型 T3 进展期胃癌"
        }

        return standard_t1, standard_t3

    def _budget_prompt_for_llm(
        self,
        prompt: str,
        *,
        reserved_generation_tokens: int,
        checkpoint_ns: str,
    ) -> str:
        """
        按 token 预算控制 prompt 长度（仅对本地 Ollama 模型启用）。
        - 预算默认严格控制在 7000 tokens 内，并且考虑 reply 占用上下文
        - 若 token 统计失败，则降级为字符截断（保守）
        """
        if self._get_env_bool("RAG_DISABLE_PROMPT_BUDGETING", False):
            return prompt

        # 检查是否使用 OpenAI 或 Anthropic 提供商，如果是则跳过 token 预算控制
        provider = getattr(self.llm, "provider", None)
        if provider in ("openai", "anthropic"):
            logger.info("Skip token budgeting for provider=%s (checkpoint=%s)", provider, checkpoint_ns)
            return prompt

        token_hard_cap = int(os.getenv("RAG_REASONING_PROMPT_TOKEN_HARD_CAP", "7000"))
        context_window = int(os.getenv("LLM_CONTEXT_WINDOW_TOKENS", "8192"))
        safety_margin = int(os.getenv("RAG_PROMPT_SAFETY_MARGIN_TOKENS", "256"))
        token_budget = min(token_hard_cap, max(1, context_window - reserved_generation_tokens - safety_margin))

        prompt_chars = len(prompt)
        logger.info(
            "Prompt budget check: checkpoint=%s, chars=%s, token_budget=%s (hard_cap=%s, context_window=%s, reserved_generation=%s, safety_margin=%s), llm(provider=%s, model=%s)",
            checkpoint_ns,
            prompt_chars,
            token_budget,
            token_hard_cap,
            context_window,
            reserved_generation_tokens,
            safety_margin,
            provider,
            getattr(self.llm, "model", "unknown"),
        )

        model = getattr(self.llm, "model", "") or os.getenv("LLM_MODEL_ID", "")
        if not model:
            logger.warning("Token budgeting skipped: missing model id (checkpoint=%s)", checkpoint_ns)
            return prompt

        # Heuristic fast-path: if the prompt is clearly small enough, skip token counting.
        # This avoids calling Ollama /api/generate (prompt_eval) which can block when the server is busy.
        try:
            ratio = float(os.getenv("RAG_SKIP_TOKEN_COUNT_CHAR_RATIO", "0.9"))
        except Exception:
            ratio = 0.9
        if ratio > 0:
            # token_budget is in tokens; prompt_chars is characters. In practice, tokens rarely exceed chars.
            # Use a conservative ratio to keep this safe.
            if prompt_chars <= int(token_budget * ratio):
                logger.info(
                    "Prompt budgeting fast-path: skip token count (checkpoint=%s, chars=%s <= budget*ratio=%s)",
                    checkpoint_ns,
                    prompt_chars,
                    int(token_budget * ratio),
                )
                return prompt

        # If Ollama is not reachable, avoid blocking token-count requests and fallback to char truncation.
        if not _ollama_is_healthy(timeout_s=float(os.getenv("RAG_OLLAMA_HEALTH_TIMEOUT_S", "1.0"))):
            fallback_char_cap = int(os.getenv("RAG_REASONING_PROMPT_CHAR_CAP", "8000"))
            if len(prompt) > fallback_char_cap:
                logger.warning(
                    "Ollama unhealthy; using char truncation. checkpoint=%s, chars=%s > cap=%s",
                    checkpoint_ns,
                    len(prompt),
                    fallback_char_cap,
                )
                return prompt[:fallback_char_cap] + "..."
            return prompt

        try:
            t0 = time.time()
            token_timeout_s = int(os.getenv("RAG_OLLAMA_TOKEN_COUNT_TIMEOUT_S", "120"))
            prompt_tokens = _count_tokens_with_ollama(prompt, model, timeout_s=token_timeout_s)
            dt_ms = int((time.time() - t0) * 1000)

            logger.info(
                "Prompt token count: checkpoint=%s, tokens=%s, chars=%s, count_ms=%s, model=%s, timeout_s=%s",
                checkpoint_ns,
                prompt_tokens,
                prompt_chars,
                dt_ms,
                model,
                token_timeout_s,
            )

            if prompt_tokens <= token_budget:
                return prompt

            logger.warning(
                "Prompt exceeds token budget, truncating: checkpoint=%s, tokens=%s > budget=%s (hard_cap=%s, context_window=%s, reserved_generation=%s, safety_margin=%s)",
                checkpoint_ns,
                prompt_tokens,
                token_budget,
                token_hard_cap,
                context_window,
                reserved_generation_tokens,
                safety_margin,
            )
            logger.info("Prompt preview(before): checkpoint=%s, head=%r tail=%r", checkpoint_ns, prompt[:300], prompt[-300:])

            t1 = time.time()
            truncated = _truncate_prefix_to_token_limit(
                prompt,
                token_limit=token_budget,
                count_tokens=lambda s: _count_tokens_with_ollama(s, model, timeout_s=token_timeout_s),
                suffix="...",
            )
            trunc_ms = int((time.time() - t1) * 1000)

            final_tokens = _count_tokens_with_ollama(truncated, model)
            final_chars = len(truncated)
            logger.warning(
                "Prompt truncated: checkpoint=%s, final_tokens=%s, final_chars=%s, trunc_ms=%s, original_tokens=%s, original_chars=%s, budget=%s",
                checkpoint_ns,
                final_tokens,
                final_chars,
                trunc_ms,
                prompt_tokens,
                prompt_chars,
                token_budget,
            )
            logger.info("Prompt preview(after): checkpoint=%s, head=%r tail=%r", checkpoint_ns, truncated[:300], truncated[-300:])
            return truncated
        except Exception as e:
            # Don't spam full stack traces for transient local server timeouts.
            logger.warning("Token-based prompt budgeting failed; fallback to char truncation. checkpoint=%s error=%s", checkpoint_ns, e)
            # If token counting fails (often due to Ollama being busy/loading), mark it unhealthy
            # briefly so subsequent iterations don't repeatedly block on the same timeout.
            try:
                _OLLAMA_HEALTH_CACHE["ok"] = False
                _OLLAMA_HEALTH_CACHE["ts"] = time.time()
            except Exception:
                pass
            fallback_char_cap = int(os.getenv("RAG_REASONING_PROMPT_CHAR_CAP", "8000"))
            if len(prompt) > fallback_char_cap:
                logger.warning(
                    "Fallback char truncation triggered: checkpoint=%s, chars=%s > cap=%s",
                    checkpoint_ns,
                    len(prompt),
                    fallback_char_cap,
                )
                return prompt[:fallback_char_cap] + "..."
            return prompt

    def _init_langgraph(self):
        """初始化LangGraph和ChromaDB"""
        try:
            # 加载多个指南文件（改进的检索文档库）
            guideline_files = [
                "clinical_decision_rules.md",      # 临床决策规则
                "case_statistical_patterns.md",    # 病例统计规律
                "quick_reference_guide.md",        # 快速参考指南
                "tnm_staging_useful.md",           # 保留原有的TNM分期知识
            ]

            all_documents = []
            for filename in guideline_files:
                guideline_path = self.data_dir / filename
                if guideline_path.exists():
                    loader = TextLoader(str(guideline_path), encoding='utf-8')
                    docs = loader.load()
                    # 为文档添加来源元数据
                    for doc in docs:
                        doc.metadata["source"] = filename
                    all_documents.extend(docs)
                    logger.info(f"Loaded guideline document: {filename}")
                else:
                    logger.warning(f"Guideline file not found: {filename}")

            if all_documents:
                # 改进的分块策略：更小的chunk，更多的overlap
                # 使用语义感知的分块方式
                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=500,        # 更小的chunk，更精准的检索
                    chunk_overlap=150,      # 更多的overlap，保持上下文连续性
                    separators=["\n## ", "\n### ", "\n\n", "\n", " ", ""],
                )
                split_docs = text_splitter.split_documents(all_documents)
                logger.info(f"Split into {len(split_docs)} document chunks")

                # 创建嵌入
                embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

                # 创建ChromaDB（先清除旧的）
                chroma_persist_dir = self.data_dir / "chromadb"
                import shutil
                if chroma_persist_dir.exists():
                    shutil.rmtree(chroma_persist_dir)

                self.chroma_db = Chroma.from_documents(
                    documents=split_docs,
                    embedding=embeddings,
                    persist_directory=str(chroma_persist_dir)
                )
                
                # 定义LangGraph状态结构（使用字典）
                
                def initial_reasoning(state):
                    # 初始推理：使用患者信息、相似病例和完整指南
                    logger.info("Starting initial reasoning with patient info, similar cases and full guideline")
                    prompt = self._build_rag_reasoning_prompt(
                        state["patient_info"],
                        state["similar_cases"],
                        1.0,  # 假设诊断完整度为1.0
                        # state["rule_filtered_stages"],
                        True,  # 使用完整指南（初始推理就使用）
                        "基于患者信息、相似病例和完整TNM分期指南进行胃癌分期诊断"
                    )
                    
                    # 添加历史对话
                    if state["conversation_history"]:
                        prompt += "\n**历史对话:**\n"
                        for msg in state["conversation_history"]:
                            prompt += f"{msg}\n"
                    
                    prompt = self._budget_prompt_for_llm(
                        prompt,
                        reserved_generation_tokens=2048,
                        checkpoint_ns="langgraph.initial_reasoning",
                    )
                    try:
                        response = self.llm.invoke(prompt, max_tokens=2048)
                    except Exception as e:
                        logger.exception("LangGraph node failed: initial_reasoning LLM invoke error=%s", e)
                        state["reasoning"] = ""
                        state["reasoning_error"] = str(e)
                        return state
                    state["reasoning"] = response
                    state["conversation_history"].append(f"用户: {prompt}")
                    state["conversation_history"].append(f"助手: {response}")
                    logger.info("Initial reasoning completed")
                    return state

                def evaluate_initial_confidence(state):
                    # 评估初始置信度，并添加相似病例一致性提升
                    recommendation = extract_recommendation(state["reasoning"])
                    state["recommendation"] = recommendation
                    base_confidence = recommendation.get("confidence", 0.0)

                    # 计算相似病例一致性并提升置信度
                    similar_cases = state.get("similar_cases", [])
                    case_agreement_bonus = 0.0

                    if len(similar_cases) >= 3:
                        t_stages = [case.get('t_stage') for case in similar_cases if case.get('t_stage') is not None]
                        n_stages = [case.get('n_stage') for case in similar_cases if case.get('n_stage') is not None]

                        from collections import Counter
                        if t_stages:
                            t_counter = Counter(t_stages)
                            most_common_t, t_count = t_counter.most_common(1)[0]
                            t_agreement = t_count / len(t_stages)
                            if t_agreement >= 0.8:
                                case_agreement_bonus += 0.15
                            elif t_agreement >= 0.6:
                                case_agreement_bonus += 0.1

                        if n_stages:
                            n_counter = Counter(n_stages)
                            most_common_n, n_count = n_counter.most_common(1)[0]
                            n_agreement = n_count / len(n_stages)
                            if n_agreement >= 0.8:
                                case_agreement_bonus += 0.1
                            elif n_agreement >= 0.6:
                                case_agreement_bonus += 0.05

                    # 应用置信度提升，最高不超过 0.95
                    adjusted_confidence = min(base_confidence + case_agreement_bonus, 0.95)
                    state["current_confidence"] = adjusted_confidence
                    state["base_confidence"] = base_confidence
                    state["case_agreement_bonus"] = case_agreement_bonus
                    state["previous_confidence"] = 0.0  # 用于提前退出判断

                    if case_agreement_bonus > 0:
                        logger.info(f"Initial confidence: {base_confidence} + {case_agreement_bonus} (case agreement) = {adjusted_confidence}, threshold: {state['confidence_threshold']}")
                    else:
                        logger.info(f"Initial confidence: {adjusted_confidence}, threshold: {state['confidence_threshold']}")
                    return state

                def check_initial_completion(state):
                    # 检查初始推理是否完成
                    if state["current_confidence"] >= state["confidence_threshold"]:
                        logger.info("Initial reasoning confidence meets threshold, completing")
                        return "complete"
                    logger.info("Initial reasoning confidence below threshold, generating keywords")
                    return "generate_keywords"

                def generate_retrieval_keywords(state):
                    # 改进：基于患者特征直接生成精准查询，而不是泛泛的关键词
                    logger.info("Generating targeted retrieval query")

                    # 直接从患者信息中提取关键特征构建查询
                    import json
                    try:
                        patient_info = state['patient_info']
                        # 尝试解析患者信息（可能是字符串或字典）
                        if isinstance(patient_info, str):
                            # 尝试提取关键特征
                            import re
                            thickness_match = re.search(r'厚[径度]?[：:]\s*([\d.]+)', patient_info)
                            length_match = re.search(r'长[径]?[：:]\s*([\d.]+)', patient_info)
                            location_match = re.search(r'位置[：:]\s*([^\n,，]+)', patient_info)
                            cea_match = re.search(r'CEA[：:]\s*([^\n,，]+)', patient_info)
                            ca199_match = re.search(r'CA199[：:]\s*([^\n,，]+)', patient_info)
                            diff_match = re.search(r'分化[：:]\s*([^\n,，]+)', patient_info)

                            # 构建查询
                            query_parts = []
                            if thickness_match:
                                query_parts.append(f"肿瘤厚度{thickness_match.group(1)}cm")
                            if length_match:
                                query_parts.append(f"肿瘤长径{length_match.group(1)}cm")
                            if location_match:
                                query_parts.append(location_match.group(1).strip())
                            if cea_match and "阳" in cea_match.group(1):
                                query_parts.append("CEA阳性")
                            if ca199_match and "阳" in ca199_match.group(1):
                                query_parts.append("CA199阳性")
                            if diff_match:
                                query_parts.append(diff_match.group(1).strip())

                            if query_parts:
                                keywords = " ".join(query_parts)
                            else:
                                # 回退到原方法
                                keywords = "胃癌分期决策规则"
                        else:
                            # 如果是字典，直接提取
                            keywords = "胃癌分期"

                    except Exception as e:
                        logger.warning(f"Failed to extract patient features, using fallback: {e}")
                        keywords = "胃癌临床分期"

                    # 同时也添加决策规则相关的词
                    if "决策" not in keywords and "规则" not in keywords:
                        keywords += " 临床决策规则"

                    state["retrieval_keywords"] = keywords
                    logger.info(f"Generated targeted retrieval query: {keywords}")
                    return state

                def retrieve_relevant_info(state):
                    # 改进的检索策略：使用MMR提高多样性，增加检索数量
                    logger.info("Retrieving relevant information based on keywords")
                    if self.chroma_db:
                        # 使用MMR（Maximal Marginal Relevance）检索，平衡相关性和多样性
                        retriever = self.chroma_db.as_retriever(
                            search_type="mmr",
                            search_kwargs={
                                "k": 4,           # 检索4个文档
                                "fetch_k": 10,    # 先取10个，再用MMR筛选
                                "lambda_mult": 0.7,  # 平衡相关性和多样性
                            }
                        )
                        query = state.get("retrieval_keywords", "")
                        docs = retriever.invoke(query)

                        # 记录检索结果来源
                        retrieved_with_source = []
                        for doc in docs:
                            source = doc.metadata.get("source", "unknown")
                            content = doc.page_content
                            retrieved_with_source.append(f"[{source}] {content}")
                            logger.debug(f"Retrieved from {source}: {content[:100]}...")

                        state["retrieved_content"] = retrieved_with_source
                        logger.info(f"Retrieved {len(state['retrieved_content'])} relevant documents")
                    return state

                def refined_reasoning(state):
                    # 使用检索到的信息进行更精细的推理 - 改进版
                    logger.info("Performing refined reasoning with retrieved information")

                    # 保存之前的推理结果，以防新的推理更差
                    previous_reasoning = state.get("reasoning", "")
                    state["previous_reasoning"] = previous_reasoning

                    prompt = self._build_rag_reasoning_prompt(
                        state["patient_info"],
                        state["similar_cases"],
                        1.0,  # 假设诊断完整度为1.0
                        # state["rule_filtered_stages"],
                        True,  # 使用指南
                        "基于患者信息、相似病例和参考指南进行胃癌分期诊断"
                    )

                    # 添加检索内容（改进的格式）
                    if state["retrieved_content"]:
                        prompt += "\n**临床决策参考信息:**\n"
                        prompt += "请重点参考以下信息，但如果与相似病例冲突，以相似病例为准:\n"
                        for i, content in enumerate(state["retrieved_content"]):
                            # 显示完整内容，但有长度限制
                            display_content = content[:600] if len(content) > 600 else content
                            prompt += f"[{i+1}] {display_content}\n"

                    # 添加历史对话
                    if state["conversation_history"]:
                        prompt += "\n**历史推理记录:**\n"
                        for msg in state["conversation_history"][-2:]:  # 只保留最近2条
                            prompt += f"{msg[:500]}...\n"

                    prompt = self._budget_prompt_for_llm(
                        prompt,
                        reserved_generation_tokens=2048,
                        checkpoint_ns="langgraph.refined_reasoning",
                    )
                    try:
                        response = self.llm.invoke(prompt, max_tokens=2048)
                    except Exception as e:
                        logger.exception("LangGraph node failed: refined_reasoning LLM invoke error=%s", e)
                        state["reasoning"] = previous_reasoning  # 回退到之前的推理
                        state["reasoning_error"] = str(e)
                        return state
                    state["reasoning"] = response
                    state["conversation_history"].append(f"用户: {prompt}")
                    state["conversation_history"].append(f"助手: {response}")
                    logger.info("Refined reasoning completed")
                    return state

                def evaluate_refined_confidence(state):
                    # 评估精细推理的置信度，并添加相似病例一致性提升和提前退出判断
                    recommendation = extract_recommendation(state["reasoning"])
                    state["recommendation"] = recommendation
                    base_confidence = recommendation.get("confidence", 0.0)

                    # 计算相似病例一致性并提升置信度
                    similar_cases = state.get("similar_cases", [])
                    case_agreement_bonus = 0.0

                    if len(similar_cases) >= 3:
                        t_stages = [case.get('t_stage') for case in similar_cases if case.get('t_stage') is not None]
                        n_stages = [case.get('n_stage') for case in similar_cases if case.get('n_stage') is not None]

                        from collections import Counter
                        if t_stages:
                            t_counter = Counter(t_stages)
                            most_common_t, t_count = t_counter.most_common(1)[0]
                            t_agreement = t_count / len(t_stages)
                            if t_agreement >= 0.8:
                                case_agreement_bonus += 0.15
                            elif t_agreement >= 0.6:
                                case_agreement_bonus += 0.1

                        if n_stages:
                            n_counter = Counter(n_stages)
                            most_common_n, n_count = n_counter.most_common(1)[0]
                            n_agreement = n_count / len(n_stages)
                            if n_agreement >= 0.8:
                                case_agreement_bonus += 0.1
                            elif n_agreement >= 0.6:
                                case_agreement_bonus += 0.05

                    # 保存前一次置信度
                    previous_confidence = state.get("current_confidence", 0.0)
                    state["previous_confidence"] = previous_confidence

                    # 应用置信度提升，最高不超过 0.95
                    adjusted_confidence = min(base_confidence + case_agreement_bonus, 0.95)
                    state["current_confidence"] = adjusted_confidence
                    state["iteration_count"] += 1

                    if case_agreement_bonus > 0:
                        logger.info(f"Refined confidence: {base_confidence} + {case_agreement_bonus} (case agreement) = {adjusted_confidence}, iteration: {state['iteration_count']}/{state['max_iterations']}")
                    else:
                        logger.info(f"Refined confidence: {adjusted_confidence}, iteration: {state['iteration_count']}/{state['max_iterations']}")
                    return state

                def check_final_completion(state):
                    # 改进的检查机制：增加置信度下降保护
                    if state["current_confidence"] >= state["confidence_threshold"]:
                        logger.info("Refined reasoning confidence meets threshold, completing")
                        return "complete"
                    elif state["iteration_count"] >= state["max_iterations"]:
                        logger.info("Max iterations reached, completing")
                        return "complete"

                    # 获取初始置信度（第一次推理后的置信度）
                    initial_confidence = state.get("initial_confidence", state.get("previous_confidence", 0.0))
                    # 保存初始置信度
                    if "initial_confidence" not in state:
                        state["initial_confidence"] = state.get("previous_confidence", 0.0)

                    current_confidence = state["current_confidence"]
                    previous_confidence = state.get("previous_confidence", 0.0)

                    confidence_improvement = current_confidence - previous_confidence
                    confidence_from_initial = current_confidence - initial_confidence

                    # 【关键保护】如果置信度比初始值下降超过0.05，立即停止，避免越检索越差
                    if confidence_from_initial < -0.05:
                        logger.warning(f"Confidence dropped significantly from initial ({initial_confidence:.2f} → {current_confidence:.2f}), stopping retrieval to avoid degradation")
                        # 回退到初始推理
                        if state.get("previous_reasoning"):
                            state["reasoning"] = state.get("previous_reasoning", state["reasoning"])
                        state["current_confidence"] = max(initial_confidence, current_confidence)
                        return "complete"

                    # 如果置信度下降，提前退出
                    if confidence_improvement < -0.03:
                        logger.info(f"Confidence decreased ({confidence_improvement:.3f}), stopping to avoid worse results")
                        return "complete"

                    # 如果这是第2次或更多迭代，且置信度提升很小，提前退出
                    if state["iteration_count"] >= 2 and confidence_improvement < 0.05:
                        logger.info(f"Confidence improvement is minimal ({confidence_improvement:.3f}), completing early to avoid useless iterations")
                        return "complete"

                    logger.info("Refined reasoning confidence still below threshold, generating new keywords")
                    return "generate_keywords"
                
                # 创建状态图（使用字典作为状态类型）
                graph = StateGraph(dict)
                graph.add_node("initial_reasoning", initial_reasoning)
                graph.add_node("evaluate_initial_confidence", evaluate_initial_confidence)
                graph.add_node("generate_keywords", generate_retrieval_keywords)
                graph.add_node("retrieve_relevant_info", retrieve_relevant_info)
                graph.add_node("refined_reasoning", refined_reasoning)
                graph.add_node("evaluate_refined_confidence", evaluate_refined_confidence)
                
                # 定义边
                graph.add_edge(START, "initial_reasoning")
                graph.add_edge("initial_reasoning", "evaluate_initial_confidence")
                graph.add_conditional_edges(
                    "evaluate_initial_confidence",
                    check_initial_completion,
                    {"complete": END, "generate_keywords": "generate_keywords"}
                )
                graph.add_edge("generate_keywords", "retrieve_relevant_info")
                graph.add_edge("retrieve_relevant_info", "refined_reasoning")
                graph.add_edge("refined_reasoning", "evaluate_refined_confidence")
                graph.add_conditional_edges(
                    "evaluate_refined_confidence",
                    check_final_completion,
                    {"complete": END, "generate_keywords": "generate_keywords"}
                )
                
                # 编译图
                memory = MemorySaver()
                self.langgraph_agent = graph.compile(checkpointer=memory)
                
                logger.info("LangGraph and ChromaDB initialized successfully with enhanced workflow")
            else:
                logger.warning(f"Guideline file not found at {guideline_path}")
        except Exception as e:
            logger.error(f"Failed to initialize LangGraph: {e}")
    
    def retrieve_and_reason(
        self,
        query_patient: dict,
        k: int = 5,
        use_bm25: bool = True,
        vector_weight: float = 0.7,
        bm25_weight: float = 0.3,
        diversity_alpha: float = 0.0,
        search_k: int = 20,  # 增加到20个候选
        candidate_k: Optional[int] = None,
        use_cross_encoder: Optional[bool] = None,
        rerank_top_n: Optional[int] = None,
        rerank_weight: Optional[float] = None,
        stage_diversity_beta: Optional[float] = None,
        use_structured_tokens: Optional[bool] = None,
        distance_threshold: float = None,
        log_metrics: bool = False,
        ground_truth_ids: list = None,
        restrict_patient_ids: Optional[List[str]] = None,
    ) -> RAGReport:
        """检索相似患者并进行推理。

        参数:
            query_patient: 查询患者特征
            k: 最终返回的相似患者数量
            use_bm25: 是否在向量检索后应用 BM25 重排序
            vector_weight: 合并向量相似度时的权重
            bm25_weight: 合并 BM25 分数时的权重
            diversity_alpha: 多样性筛选时冗余惩罚系数 (0-1)
            search_k: 向量数据库内部检索的候选数量
            candidate_k: 初筛候选数量（用于 BM25/CE 重排和多样性过滤），默认来自环境变量 RAG_CANDIDATE_K
            use_cross_encoder: 是否启用 Cross-Encoder 语义精排（默认来自 RAG_USE_CROSS_ENCODER_RERANK）
            rerank_top_n: 对前 N 个候选做 Cross-Encoder 打分（默认来自 RAG_RERANK_TOP_N）
            rerank_weight: CE 与 hybrid_score 融合权重（默认来自 RAG_RERANK_WEIGHT）
            stage_diversity_beta: 分期重复惩罚系数（默认来自 RAG_STAGE_DIVERSITY_BETA，0 关闭）
            use_structured_tokens: 是否将病理结构化 tokens 拼入 BM25/CE 文本（默认 True）
            distance_threshold: 仅保留距离小于此值的项
            log_metrics: 如果为 True，则在日志中输出简单检索指标
            ground_truth_ids: 可选的真实相关 ID 列表，用于计算 recall@k
        """

        use_structured_tokens = True if use_structured_tokens is None else bool(use_structured_tokens)
        candidate_k = candidate_k if candidate_k is not None else self._get_env_int("RAG_CANDIDATE_K", 100)
        llm_pool_k = self._get_env_int("RAG_LLM_POOL_K", 20)
        use_cross_encoder = use_cross_encoder if use_cross_encoder is not None else self._get_env_bool("RAG_USE_CROSS_ENCODER_RERANK", False)
        rerank_top_n = rerank_top_n if rerank_top_n is not None else self._get_env_int("RAG_RERANK_TOP_N", 50)
        rerank_weight = rerank_weight if rerank_weight is not None else self._get_env_float("RAG_RERANK_WEIGHT", 0.1)
        stage_diversity_beta = stage_diversity_beta if stage_diversity_beta is not None else self._get_env_float("RAG_STAGE_DIVERSITY_BETA", 0.0)
        
        # Step 1: 向量化查询
        query_vector = self.vector_db.vectorize_query(query_patient)

        # optional metrics logging using ground truth
        if log_metrics and ground_truth_ids is not None:
            metrics = self.vector_db.evaluate_retrieval(query_vector, ground_truth_ids, k=k)
            logger.info(f"Retrieval metrics before rerank: {metrics}")

        # Step 2: 多维度相似检索（取 candidate_k 个候选），排除 query 本人
        per_dim_k = max(int(search_k or 0), 50)
        candidate_patients = self.similarity_retriever.search(
            query_patient=query_patient,
            k=int(candidate_k),
            exclude_patient_id=query_patient.get('patient_id'),
            per_dim_k=per_dim_k,
            distance_threshold=distance_threshold,
            restrict_patient_ids=restrict_patient_ids,
        )

        # Step 3: BM25重排（可选）
        if use_bm25 and len(candidate_patients) > 0:
            candidate_patients = self._rerank_with_bm25(
                query_patient,
                candidate_patients,
                vector_weight=vector_weight,
                bm25_weight=bm25_weight,
                use_structured_tokens=use_structured_tokens,
            )

        # Step 3.5: Cross-Encoder 语义精排（可选）
        if use_cross_encoder and len(candidate_patients) > 0:
            candidate_patients = self._rerank_with_cross_encoder(
                query_patient=query_patient,
                candidates=candidate_patients,
                rerank_top_n=int(rerank_top_n),
                rerank_weight=float(rerank_weight),
                use_structured_tokens=use_structured_tokens,
            )

        # Step 4: 多样性过滤（修复：让 MMR 向量包含病理语义；可选分期重复惩罚）
        if diversity_alpha > 0 and len(candidate_patients) > 0:
            final_patients = self._ensure_diversity(
                candidate_patients,
                query_vector,
                min(int(llm_pool_k), len(candidate_patients)),
                alpha=diversity_alpha,
                stage_diversity_beta=float(stage_diversity_beta),
            )
        else:
            final_patients = candidate_patients[:min(int(llm_pool_k), len(candidate_patients))]

        # Step 4.5: 强制分期多样性（打破回声室效应）
        # 确保检索结果包含不同 T 分期的病例，让 LLM 进行鉴别诊断而非盲目跟票
        if len(final_patients) >= 5:
            final_patients = self.enforce_stage_diversity(final_patients, target_k=min(int(llm_pool_k), len(final_patients)))

        # Step 5: 获取详细信息（metadata已在search结果中）
        similar_cases = []
        for p in final_patients:
            case = p['metadata'].copy()
            case['patient_id'] = p['patient_id']
            case['similarity'] = p['similarity']
            case['ultrasound_report'] = p.get('ultrasound_report', '')
            if p.get("similarity_breakdown") is not None:
                case["similarity_breakdown"] = p.get("similarity_breakdown")
            similar_cases.append(case)

        # Step 6: 保存相似病例到JSON文件（用于调试/可追溯）
        patient_id = query_patient.get('patient_id', 'unknown')
        similar_cases_path = self.data_dir / f"similar_cases_{patient_id}.json"
        import json
        with open(similar_cases_path, 'w', encoding='utf-8') as f:
            json.dump(similar_cases, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved {len(similar_cases)} similar cases to {similar_cases_path}")

        # Step 7: 让LLM选择最相关的5个病例
        selected_cases = self._select_relevant_cases(query_patient, similar_cases)

        # Step 8: 检查诊断数据完整性
        diagnosis_complete_count = sum(
            1 for c in selected_cases 
            if c.get('t_stage') is not None and c.get('n_stage') is not None 
            and c.get('m_stage') is not None
        )
        diagnosis_completeness = diagnosis_complete_count / len(selected_cases) if selected_cases else 0

        # Step 9: 规则过滤已不适用，已删除

        # Step 10: 让LLM生成初始问题
        # remaining_questions = self._generate_initial_questions(query_patient, selected_cases)

        # logger.info(f"_generate_initial_questions: Generated {len(remaining_questions)} initial questions")
        
        # Step 11: 初始化会话状态
        session_state = SessionState(
            patient_info=query_patient,
            similar_cases=selected_cases,
            conversation_history=[],
            retrieved_content=[],
            # rule_filtered_stages={},
            # remaining_questions=remaining_questions,
            current_confidence=0.0,
            iteration_count=0
        )


        
        # Step 11: 多次推理直到达到足够置信度
        final_recommendation, final_confidence, final_reasoning, final_cases = self._multi_round_reasoning(
            session_state, diagnosis_completeness
        )

        # 更新变量以便生成报告
        selected_cases = final_cases
        cleaned_reasoning = final_reasoning
        recommendation = final_recommendation
        use_guideline = True  # 多次推理过程中已使用指南
        guideline_reason = "多次推理过程中使用了指南信息"
        
        # Step 12: 生成报告
        # rag_reasoning 使用清理后的内容（便于前端展示和 JSON 解析）
        display_reasoning = cleaned_reasoning
        
        # 提取推荐分期
        if isinstance(recommendation, dict):
            t_stage = recommendation.get("recommended_t_stage", "未知") or "未知"
            n_stage = recommendation.get("recommended_n_stage", "N0") or "N0"
            m_stage = recommendation.get("recommended_m_stage", "M0") or "M0"
            recommended_stage = f"{t_stage}{n_stage}{m_stage}"
        else:
            recommended_stage = str(recommendation)
        
        # 计算病例一致性
        def calculate_case_agreement(similar_cases: list) -> float:
            """
            计算相似病例之间的一致性得分
            """
            if not similar_cases or len(similar_cases) < 2:
                return 1.0

            # 统计 T 分期的分布
            stages = [case.get('t_stage') for case in similar_cases if case.get('t_stage') is not None]
            stages = [s for s in stages if s is not None]
            if not stages:
                return 1.0
            most_common_stage = max(set(stages), key=stages.count)
            agreement_count = stages.count(most_common_stage)

            return agreement_count / len(stages)
        
        case_agreement = calculate_case_agreement(selected_cases)
        
        # 将advanced_rag.py中新增的字段以log的形式写入app.log中
        logger.info(f"Advanced RAG additional fields: recommended_stage={recommended_stage}, case_agreement_score={case_agreement}, used_guideline={use_guideline}, guideline_reason={guideline_reason}")

        # 方案三：M 分期置信度降级与多模态补充声明
        if isinstance(recommendation, dict):
            recommendation = self._postprocess_m_stage(recommendation, query_patient)

        return RAGReport(
            query_patient_id=str(query_patient.get('patient_id', 'unknown')),
            similar_cases=selected_cases,
            rag_reasoning=display_reasoning,
            recommendation=recommendation,
            confidence=final_confidence
        )

    def _rerank_with_bm25(
        self,
        query_patient: dict,
        candidates: list,
        vector_weight: float = 0.7,
        bm25_weight: float = 0.3,
        use_structured_tokens: bool = True,
    ) -> list:
        """使用BM25对候选患者重排

        Args:
            query_patient: 原始查询患者（用于构建检索文本）
            candidates: 向量检索得到的患者列表，每项至少包含
                'similarity' 和 'ultrasound_report' 字段。
            vector_weight: 向量相似度的权重，默认为0.7
            bm25_weight: BM25分数的权重，默认为0.3
        """

        query_text = self._build_query_text_for_retrieval(query_patient, use_structured_tokens=use_structured_tokens)

        # 用每个候选患者的病理文本构建语料
        corpus = []
        for p in candidates:
            doc_text = self._build_doc_text_for_rerank(p, use_structured_tokens=use_structured_tokens)
            corpus.append(doc_text.split())

        if not corpus:
            return candidates

        bm25 = BM25Okapi(corpus)
        bm25_scores = bm25.get_scores(query_text.split())
        normalized_bm25 = _normalize_bm25(bm25_scores)

        # 融合向量相似度 + BM25分数
        for candidate, bm25_score in zip(candidates, normalized_bm25):
            candidate['hybrid_score'] = (
                vector_weight * candidate['similarity']
                + bm25_weight * float(bm25_score)
            )

        return sorted(candidates, key=lambda x: x['hybrid_score'], reverse=True)

    def _rerank_with_cross_encoder(
        self,
        *,
        query_patient: dict,
        candidates: list,
        rerank_top_n: int = 50,
        rerank_weight: float = 0.6,
        use_structured_tokens: bool = True,
    ) -> list:
        """Apply Cross-Encoder rerank to top-N candidates and blend with hybrid_score/similarity."""
        if not candidates:
            return candidates

        top_n = max(1, min(int(rerank_top_n), len(candidates)))
        reranker = self._get_cross_encoder_reranker()
        if not reranker.is_enabled:
            logger.info("Cross-Encoder rerank skipped (disabled): %s", reranker.disabled_reason)
            return candidates

        query_text = self._build_query_text_for_retrieval(query_patient, use_structured_tokens=use_structured_tokens)
        doc_texts = [self._build_doc_text_for_rerank(c, use_structured_tokens=use_structured_tokens) for c in candidates[:top_n]]

        ce_scores_norm, ce_result = reranker.rerank(query_text=query_text, doc_texts=doc_texts, normalize=True)
        if ce_result.disabled_reason:
            logger.info("Cross-Encoder rerank failed, fallback to previous ranking: %s", ce_result.disabled_reason)
            return candidates

        logger.info(
            "Cross-Encoder rerank applied: model=%s top_n=%s took_ms=%s weight=%s",
            ce_result.model_name,
            top_n,
            ce_result.took_ms,
            rerank_weight,
        )

        w = float(max(0.0, min(1.0, rerank_weight)))
        for i in range(top_n):
            base = candidates[i].get("hybrid_score", candidates[i].get("similarity", 0.0))
            candidates[i]["ce_score"] = float(ce_scores_norm[i])
            candidates[i]["final_score"] = (1 - w) * float(base) + w * float(ce_scores_norm[i])

        # for the rest, keep their base score as final_score so sorting is consistent
        for i in range(top_n, len(candidates)):
            base = candidates[i].get("hybrid_score", candidates[i].get("similarity", 0.0))
            candidates[i]["final_score"] = float(base)

        return sorted(candidates, key=lambda x: x.get("final_score", x.get("hybrid_score", x.get("similarity", 0.0))), reverse=True)

    def enforce_stage_diversity(self, candidates: List[dict], target_k: int = 5) -> List[dict]:
        """
        强制分期多样性：如果前 k 个病例分期过于单一，强制混入不同分期的病例

        Args:
            candidates: 候选病例列表（已按相似度排序）
            target_k: 最终需要的病例数

        Returns:
            重排后的病例列表，保证分期多样性
        """
        if len(candidates) <= target_k:
            return candidates

        # 提取前 20 个候选的分期信息
        top_candidates = candidates[:20]

        # 统计 T 分期分布
        t_stage_counts = {}
        for cand in top_candidates:
            meta = cand.get("metadata", {}) or {}
            t_stage = meta.get("t_stage", "Unknown")
            t_stage_counts[t_stage] = t_stage_counts.get(t_stage, 0) + 1

        # 检查是否过于单一（超过 70% 为同一个分期，或只有一个分期）
        stages = list(t_stage_counts.keys())
        if len(stages) == 1 or (len(stages) > 0 and max(t_stage_counts.values()) / target_k >= 0.7):
            dominant_stage = max(t_stage_counts.items(), key=lambda x: x[1])[0]
            logger.info(f"Candidates are dominated by T{dominant_stage}, enforcing stage diversity")

            # 保留大部分原顺序的候选
            diverse_candidates = []
            # 添加不同分期的病例到结果中
            other_stages_added = 0

            # 先按原顺序添加，但确保混入不同分期
            for i, cand in enumerate(top_candidates):
                meta = cand.get("metadata", {}) or {}
                cand_t_stage = meta.get("t_stage", "Unknown")

                if cand_t_stage == dominant_stage:
                    diverse_candidates.append(cand)
                elif other_stages_added < 2:
                    # 将不同分期的病例插入到中间位置
                    insert_pos = min(len(diverse_candidates), len(diverse_candidates) // 2 + other_stages_added)
                    diverse_candidates.insert(insert_pos, cand)
                    other_stages_added += 1
                    patient_id = cand.get("patient_id", "unknown")
                    logger.info(f"Added T{cand_t_stage} case {patient_id} for diversity at position {insert_pos}")

            # 如果还没有足够的不同分期，从更后面的候选中找
            if other_stages_added < 2:
                for cand in candidates[20:]:
                    meta = cand.get("metadata", {}) or {}
                    cand_t_stage = meta.get("t_stage", "Unknown")
                    if cand_t_stage != dominant_stage and other_stages_added < 2:
                        insert_pos = len(diverse_candidates) // 2
                        diverse_candidates.insert(insert_pos, cand)
                        other_stages_added += 1
                        patient_id = cand.get("patient_id", "unknown")
                        logger.info(f"Added T{cand_t_stage} case {patient_id} from extended candidates at position {insert_pos}")

            return diverse_candidates[:target_k]
        else:
            # 已经有多个分期，按原顺序返回
            logger.info(f"Candidates have good stage diversity: {t_stage_counts}")
            return top_candidates[:target_k]

    def _postprocess_m_stage(self, result: dict, query_patient: dict) -> dict:
        """
        M 分期后处理：根据临床现实进行调整（方案三）

        由于超声无法定性 M1，需要：
        1. 降低 M0 的置信度
        2. 高危情况下提示 Mx 或建议进一步检查
        """
        # 从结果中提取分期信息
        if isinstance(result, dict):
            recommended_m = result.get("recommended_m_stage", "M0")
            confidence = float(result.get("confidence", 0.8))
            n_stage = result.get("recommended_n_stage", "N0")
            t_stage = result.get("recommended_t_stage", "T2")
        else:
            # 如果 result 不是 dict，直接返回
            logger.warning(f"[rag_reasoning] Result is not a dict: {type(result)}, skipping M-stage postprocessing")
            return result

        # 提取查询患者的高危因素
        tumor_length = float(query_patient.get("tumor_length", 0.0) or 0.0)
        tumor_thickness = float(query_patient.get("tumor_thickness", 0.0) or 0.0)

        # 判断是否为 M1 高危
        is_high_risk = False
        risk_factors = []

        if n_stage and n_stage.startswith("N") and len(n_stage) > 1 and n_stage[1].isdigit():
            n_stage_num = int(n_stage[1])
            if n_stage_num >= 1:
                is_high_risk = True
                risk_factors.append(f"淋巴结转移阳性 ({n_stage})")

        if t_stage and t_stage.startswith("T") and len(t_stage) > 1 and t_stage[1].isdigit():
            t_stage_num = int(t_stage[1])
            if t_stage_num >= 3:
                is_high_risk = True
                risk_factors.append(f"T 分期为 {t_stage}")

        if tumor_thickness >= 2.5:
            is_high_risk = True
            risk_factors.append(f"肿瘤厚度较大 ({tumor_thickness}cm)")

        if tumor_length >= 5.0:
            is_high_risk = True
            risk_factors.append(f"肿瘤长度较大 ({tumor_length}cm)")

        # 调整 M 分期结果
        if is_high_risk and recommended_m == "M0":
            # 高危但预测 M0，需要降级置信度并添加警告
            result["recommended_m_stage"] = "M0 (High Risk)"
            result["m_stage_warning"] = (
                f"注意：患者存在 M1 高危因素（{', '.join(risk_factors)}）。"
                f"胃部超声无法可靠排除远处转移，建议进行 CT/PET-CT 检查以明确 M 分期。"
            )
            # 降低整体置信度
            result["confidence"] = min(confidence, 0.6)
            logger.info(
                f"[rag_reasoning] M-stage high risk flagged for patient {query_patient.get('patient_id')}: "
                f"risk_factors={risk_factors}, confidence reduced to {result['confidence']}"
            )

        elif not is_high_risk and recommended_m == "M0":
            # 低危但仍需说明局限性
            result["m_stage_note"] = (
                "基于现有超声特征，未见明确远处转移征象。"
                "但胃部超声对远处转移的评估能力有限，必要时请结合其他影像学检查。"
            )

        return result

    def _ensure_diversity(
        self,
        candidates: list,
        query_vector: np.ndarray,
        k: int,
        alpha: float = 0.3,
        stage_diversity_beta: float = 0.0,
    ) -> list:
        """MMR多样性过滤

        Args:
            candidates: 候选列表，必须含有 'similarity' 或者 'hybrid_score'
            query_vector: 原始查询向量（用于可选扩展，目前并未直接使用）
            k: 目标数量
            alpha: MMR 中的冗余惩罚系数，alpha 越大表示越重视多样性
            stage_diversity_beta: 分期重复惩罚系数（0关闭），用于在已选集合内降低重复 TNM 的概率
        """
        if len(candidates) <= k:
            return candidates

        # 为每个候选生成向量（用于 MMR 多样性；传入 ultrasound_report 以保持接口一致）
        candidate_vectors = []
        for c in candidates:
            meta = c.get('metadata', {})
            patient_for_vec = dict(meta or {})
            # ensure ultrasound report is included so semantic embedding is part of vector
            patient_for_vec["ultrasound_report"] = c.get(
                "ultrasound_report",
                patient_for_vec.get("ultrasound_report", ""),
            )
            vec = self.vector_db.vectorize_query(patient_for_vec)
            candidate_vectors.append(vec)

        selected_indices = [0]  # 先选最相似的
        remaining = list(range(1, len(candidates)))

        def staging_tuple(idx: int) -> tuple:
            meta = candidates[idx].get("metadata", {}) or {}
            return (meta.get("t_stage"), meta.get("n_stage"), meta.get("m_stage"))

        while len(selected_indices) < k and remaining:
            best_idx = None
            best_mmr = -1

            for idx in remaining:
                # 与查询的相关性
                # NOTE: prefer final_score when Cross-Encoder rerank is enabled.
                relevance = candidates[idx].get(
                    'final_score',
                    candidates[idx].get('hybrid_score', candidates[idx]['similarity']),
                )
                # 与已选集合的最大相似度（惩罚冗余）
                max_sim = max(
                    1 - cosine_distance(candidate_vectors[idx], candidate_vectors[s])
                    for s in selected_indices
                )
                mmr = (1 - alpha) * float(relevance) - alpha * float(max_sim)

                beta = float(stage_diversity_beta or 0.0)
                if beta > 0:
                    stg = staging_tuple(idx)
                    dup_count = sum(1 for s in selected_indices if staging_tuple(s) == stg)
                    if dup_count > 0:
                        # penalize duplicates proportionally to how many are already selected
                        mmr -= beta * (dup_count / max(1, len(selected_indices)))
                if mmr > best_mmr:
                    best_mmr = mmr
                    best_idx = idx

            if best_idx is not None:
                selected_indices.append(best_idx)
                remaining.remove(best_idx)

        return [candidates[i] for i in selected_indices]

    def _select_relevant_cases(self, query_patient: dict, similar_cases: list) -> list:
        """
        让LLM从20个相似病例中选择最相关的5个
        """
        # 构建病例摘要（只包含关键信息）
        case_summaries = []
        for i, case in enumerate(similar_cases, 1):
            c_sex = _safe_decode(case.get('sex'), SEX_DECODE)
            c_loc = _safe_decode(case.get('location'), LOCATION_DECODE)
            c_t = _safe_decode(case.get('t_stage'), T_STAGE_DECODE)
            c_n = _safe_decode(case.get('n_stage'), N_STAGE_DECODE)
            c_m = _safe_decode(case.get('m_stage'), M_STAGE_DECODE)
            
            summary = f"病例{i}（相似度: {case.get('similarity', '?')}）: "
            summary += f"性别: {c_sex}, 年龄: {case.get('age', '?')}岁, "
            summary += f"肿瘤: 长径{case.get('tumor_length', '?')}cm × 厚径{case.get('tumor_thickness', '?')}cm, "
            summary += f"位置: {c_loc}, 分期: {c_t} {c_n} {c_m}"
            case_summaries.append(summary)
        
        # 构建选择提示
        prompt = f"""
        你是一位胃癌病理诊断专家。现在有一个新患者需要诊断，我们已经找到了20个相似病例。

        **新患者信息:**
        - ID: {query_patient.get('patient_id', 'unknown')}
        - 性别: {_safe_decode(query_patient.get('sex'), SEX_DECODE)} | 年龄: {query_patient.get('age', '未知')}岁
        - 肿瘤大小: 长径{query_patient.get('tumor_length', '?')}cm × 厚径{query_patient.get('tumor_thickness', '?')}cm
        - 超声位置: {_safe_decode(query_patient.get('location'), LOCATION_DECODE)}
        - CEA: {'阳性' if query_patient.get('cea') == 1 else '阴性'}
        - CA199: {'阳性' if query_patient.get('ca199') == 1 else '阴性'}
        - 超声报告: {_clean_pathology(query_patient.get('ultrasound_report', '无'))}
        """
        
        # 添加图像特征信息
        if 'texture' in query_patient or 'morphology' in query_patient or 'physical' in query_patient:
            prompt += """
        **图像特征:**
        """
            
        if 'morphology' in query_patient:
            morphology = query_patient['morphology']
            prompt += f"- 形态特征: {morphology}\n"
            
        if 'physical' in query_patient:
            physical = query_patient['physical']
            prompt += f"- 物理特征: {physical}\n"
            
        if 'texture' in query_patient:
            texture = query_patient['texture']
            prompt += f"- 纹理特征: {texture}\n"
            
        prompt += """

        **20个相似病例摘要:**
        """
        
        for summary in case_summaries:
            prompt += f"- {summary}\n"
        
        prompt += """

**任务:**
从上述20个相似病例中，选择最能帮助诊断新患者的5个病例。
选择标准：
1. 与新患者的临床特征最相似
2. 诊断信息完整
3. 能为新患者的分期诊断提供最有价值的参考

**请先返回选中的病例编号（如：1,3,5,7,9），然后在新的一行中简要说明选择原因。**
例如：
1,3,5,7,9
选择原因：这些病例与新患者的肿瘤位置、大小和分期相关特征最相似，且诊断信息完整，能为分期提供重要参考。
"""
        
        try:
            response = self.llm.invoke(prompt, max_tokens=200)
            # 提取病例编号和选择原因
            lines = response.strip().split('\n')
            selected_indices = []
            selection_reason = ""
            
            if lines:
                # 第一行是病例编号
                try:
                    selected_indices = re.findall(r'\d+', lines[0])
                    # 确保索引有效且在范围内
                    valid_indices = []
                    for idx in selected_indices:
                        try:
                            index = int(idx) - 1
                            if 0 <= index < len(similar_cases):
                                valid_indices.append(index)
                        except (ValueError, IndexError):
                            continue
                    selected_indices = valid_indices
                except Exception:
                    logger.warning(f"Failed to parse selected indices from LLM response: {lines[0]}")
                    logger.info("Falling back to default selection of top 5 cases")
                    selected_indices = []
                
                # 第二行及以后是选择原因
                if len(lines) > 1:
                    selection_reason = ' '.join(lines[1:])
                    # 移除可能的"选择原因："前缀
                    if selection_reason.startswith('选择原因：'):
                        selection_reason = selection_reason[5:].strip()
            
            # 确保选择5个
            if len(selected_indices) >= 5:
                selected_indices = selected_indices[:5]
            elif len(selected_indices) < 5:
                # 如果选择不足5个，从剩余病例中按相似度补充
                try:
                    remaining_indices = [i for i in range(len(similar_cases)) if i not in selected_indices]
                    remaining_indices.sort(key=lambda i: similar_cases[i].get('similarity', 0), reverse=True)
                    selected_indices.extend(remaining_indices[:5 - len(selected_indices)])
                except Exception:
                    # 如果排序失败，直接取前5个
                    selected_indices = list(range(min(5, len(similar_cases))))
            
            # 获取选中的病例
            try:
                selected_cases = [similar_cases[i] for i in selected_indices]
                logger.info(f"Selected cases: {[i+1 for i in selected_indices]}")
                if selection_reason:
                    logger.info(f"Selection reason: {selection_reason}")
                else:
                    logger.info("No selection reason provided by LLM")
                return selected_cases
            except (IndexError, TypeError):
                # 索引错误时返回前5个
                logger.error("Case selection failed: list index out of range")
                return similar_cases[:5]
        except Exception as e:
            logger.error(f"Case selection failed: {e}")
            # 失败时返回前5个
            return similar_cases[:5]

    def _extract_guideline_toc(self, guideline_content: str) -> str:
        """
        从指南内容中提取标题目录
        """
        # 提取所有标题（#开头的行）
        toc = []
        lines = guideline_content.split('\n')
        for line in lines:
            line = line.strip()
            if line.startswith('##'):
                toc.append(line)
        return '\n'.join(toc)

    def _check_guideline_need(self, query_patient: dict, selected_cases: list) -> tuple[bool, str]:
        """
        让LLM判断是否需要读取辅助信息（分期特点总结）
        
        Returns:
            tuple[bool, str]: (是否需要, 需要的原因)
        """
        # 读取指南文件内容
        guideline_content = self._read_guideline_file()
        # 提取标题目录
        guideline_toc = self._extract_guideline_toc(guideline_content)
        
        # - 分化程度: {_safe_decode(query_patient.get('differentiation'), DIFF_DECODE)}
        # - Lauren分型: {_safe_decode(query_patient.get('lauren'), LAUREN_DECODE)}

        # 构建提示
        prompt = f"""
        你是一位胃癌病理诊断专家。现在有一个新患者需要诊断，我们已经选择了5个相似病例。

        **新患者信息:**
        - ID: {query_patient.get('patient_id', 'unknown')}
        - 性别: {_safe_decode(query_patient.get('sex'), SEX_DECODE)} | 年龄: {query_patient.get('age', '未知')}岁
        - 肿瘤大小: 长径{query_patient.get('tumor_length', '?')}cm × 厚径{query_patient.get('tumor_thickness', '?')}cm
        - 超声位置: {_safe_decode(query_patient.get('location'), LOCATION_DECODE)}
        - CEA: {'阳性' if query_patient.get('cea') == 1 else '阴性'}
        - CA199: {'阳性' if query_patient.get('ca199') == 1 else '阴性'}
        - 超声报告: {_clean_pathology(query_patient.get('ultrasound_report', '无'))}
        """
        
        # 添加图像特征信息
        if 'texture' in query_patient or 'morphology' in query_patient or 'physical' in query_patient:
            prompt += """
        **图像特征:**
        """
            
        if 'morphology' in query_patient:
            morphology = query_patient['morphology']
            prompt += f"- 形态特征: {morphology}\n"
            
        if 'physical' in query_patient:
            physical = query_patient['physical']
            prompt += f"- 物理特征: {physical}\n"
            
        if 'texture' in query_patient:
            texture = query_patient['texture']
            prompt += f"- 纹理特征: {texture}\n"
            
        prompt += """

        **选择的5个相似病例:**
        """
        
        for i, case in enumerate(selected_cases, 1):
            c_sex = _safe_decode(case.get('sex'), SEX_DECODE)
            c_loc = _safe_decode(case.get('location'), LOCATION_DECODE)
            c_diff = _safe_decode(case.get('differentiation'), DIFF_DECODE)
            c_lauren = _safe_decode(case.get('lauren'), LAUREN_DECODE)
            c_t = _safe_decode(case.get('t_stage'), T_STAGE_DECODE)
            c_n = _safe_decode(case.get('n_stage'), N_STAGE_DECODE)
            c_m = _safe_decode(case.get('m_stage'), M_STAGE_DECODE)
            
            prompt += f"""
            患者{i}（相似度: {case.get('similarity', '?')}）:
            - 性别: {c_sex} | 年龄: {case.get('age', '?')}岁
            - 肿瘤: 长径{case.get('tumor_length', '?')}cm × 厚径{case.get('tumor_thickness', '?')}cm | 位置: {c_loc}
            - CEA: {'阳性' if case.get('cea') == 1 else '阴性'} | CA199: {'阳性' if case.get('ca199') == 1 else '阴性'}
            - 分化: {c_diff} | Lauren: {c_lauren}
            - **已验证分期: {c_t} {c_n} {c_m}**
            """
        
        prompt += f"""

**胃癌分期特点总结文件的标题目录:**
{guideline_toc}

**任务:**
判断是否需要读取胃癌各分期的特点总结来辅助诊断。

**请按照以下格式回答:**
需要/不需要
原因：[简要说明原因，如需要，可指出需要参考的具体章节]

**判断标准:**
- 如果新患者的特征与相似病例的特征存在明显差异，需要读取辅助信息
- 如果相似病例的分期不一致，需要读取辅助信息
- 如果新患者的特征较为特殊，需要读取辅助信息
- 否则，可以不需要
"""
        
        try:
            response = self.llm.invoke(prompt, max_tokens=200)
            lines = response.strip().split('\n')
            use_guideline = False
            reason = ""
            
            if lines:
                # 第一行是是否需要
                if '需要' in lines[0]:
                    use_guideline = True
                
                # 第二行及以后是原因
                if len(lines) > 1:
                    for line in lines[1:]:
                        if line.startswith('原因：'):
                            reason = line[3:].strip()
                            break
            
            logger.info(f"Guideline needed: {use_guideline}, Reason: {reason}")
            return use_guideline, reason
        except Exception as e:
            logger.error(f"Guideline check failed: {e}")
            return False, ""

    def _read_guideline_file(self) -> str:
        """
        读取辅助信息文件
        """
        guideline_path = self.data_dir / "tnm_staging_useful.md"
        try:
            with open(guideline_path, 'r', encoding='utf-8') as f:
                content = f.read()
            logger.info(f"Successfully read guideline file: {guideline_path}")
            return content
        except Exception as e:
            logger.error(f"Failed to read guideline file: {e}")
            return ""

    def _extract_relevant_guideline_content(self, guideline_content: str, reason: str) -> str:
        """
        根据需要的原因提取相关的指南内容，优先返回目录结构+相关章节

        Args:
            guideline_content: 完整的指南内容
            reason: 需要指南的原因

        Returns:
            提取的相关内容
        """
        # 解析目录结构
        lines = guideline_content.split('\n')
        toc = []
        sections = {}
        current_section = []
        current_title = None

        for line in lines:
            # 检测标题行
            if line.startswith('# '):
                if current_title:
                    sections[current_title] = '\n'.join(current_section)
                current_title = line.strip()
                current_section = [line]
                toc.append(line.strip())
            elif line.startswith('## ') or line.startswith('### '):
                if current_title:
                    sections[current_title] = '\n'.join(current_section)
                current_title = line.strip()
                current_section = [line]
                toc.append(line.strip())
            elif current_title:
                current_section.append(line)

        # 保存最后一个section
        if current_title and current_section:
            sections[current_title] = '\n'.join(current_section)

        # 构建目录字符串
        toc_str = "**胃癌TNM分期指南目录：**\n" + '\n'.join(toc) + "\n\n"

        # 根据reason关键词提取相关章节
        relevant_titles = []
        reason_lower = reason.lower()

        # T分期相关
        if any(keyword in reason_lower for keyword in ['t', 't1', 't2', 't3', 't4', 't分期', '浸润深度', '肿瘤大小']):
            relevant_titles.extend(['## T分期特点', '### T1分期', '### T2分期', '### T3分期', '### T4分期'])

        # N分期相关
        if any(keyword in reason_lower for keyword in ['n', 'n0', 'n1', 'n2', 'n3', 'n分期', '淋巴结']):
            relevant_titles.extend(['## N分期特点', '### N0分期', '### N1分期', '### N2分期', '### N3分期'])

        # M分期相关
        if any(keyword in reason_lower for keyword in ['m', 'm0', 'm1', 'm分期', '远处转移']):
            relevant_titles.extend(['### M分期特点'])

        # 如果没有匹配到关键词，返回目录+前两个主要章节
        if not relevant_titles:
            relevant_titles = ['## T分期特点', '## N分期特点']

        # 收集相关内容
        relevant_content = []
        for title in relevant_titles:
            if title in sections:
                relevant_content.append(sections[title])

        # 组合最终内容
        result = toc_str + "**相关章节内容：**\n\n" + '\n\n'.join(relevant_content)

        # 控制总长度
        max_length = 6000
        if len(result) > max_length:
            result = result[:max_length] + "\n\n...（指南已截断，完整目录见上方）"

        return result
    
    def _multi_round_reasoning(self, session_state: SessionState, diagnosis_completeness: float) -> tuple:
        """
        多轮推理直到达到足够置信度
        
        Args:
            session_state: 会话状态对象
            diagnosis_completeness: 诊断数据完整度
            
        Returns:
            tuple: (最终推荐, 最终置信度, 最终推理文本, 最终病例)
        """
        try:
            # 使用LangGraph进行推理（如果可用）
            if self.langgraph_agent and LANGGRAPH_AVAILABLE:
                # 准备初始状态
                initial_state = {
                    "patient_info": session_state.patient_info,
                    "similar_cases": session_state.similar_cases,
                    "conversation_history": session_state.conversation_history,
                    "retrieved_content": session_state.retrieved_content,
                    # "rule_filtered_stages": session_state.rule_filtered_stages,
                    # "remaining_questions": session_state.remaining_questions,
                    "current_confidence": session_state.current_confidence,
                    "iteration_count": session_state.iteration_count,
                    "max_iterations": session_state.max_iterations,
                    "confidence_threshold": session_state.confidence_threshold,
                    "recommendation": {},
                    "reasoning": ""
                }
                
                # 运行LangGraph工作流
                config = RunnableConfig(
                    configurable={
                        "thread_id": f"patient_{session_state.patient_info.get('patient_id', 'unknown')}",
                        "checkpoint_ns": "rag_reasoning",
                        "checkpoint_id": f"推理_{session_state.iteration_count}"
                    }
                )
                result = self.langgraph_agent.invoke(initial_state, config)
                
                # 提取结果
                recommendation = result.get("recommendation", {})
                current_confidence = result.get("current_confidence", 0.0)
                raw_reasoning = result.get("reasoning", "") or ""
                cleaned_reasoning = _strip_think_blocks(raw_reasoning)
                
                # 检查是否返回空响应
                if not cleaned_reasoning:
                    logger.error(
                        "Multi-round reasoning failed: cleaned reasoning empty (langgraph). raw_len=%s, contains_think=%s, keys=%s",
                        len(raw_reasoning),
                        "<think>" in raw_reasoning,
                        list(result.keys()),
                    )
                    logger.error("LangGraph raw reasoning preview: head=%r tail=%r", raw_reasoning[:300], raw_reasoning[-300:])
                    # 使用兜底推荐
                    recommendation = self._generate_fallback_recommendation(session_state.similar_cases)
                    cleaned_reasoning = "LLM返回空响应，使用基于相似病例的统计推荐"
                    current_confidence = 0.5
                
                # 更新会话状态
                session_state.current_confidence = current_confidence
                session_state.conversation_history = result.get("conversation_history", [])
                session_state.retrieved_content = result.get("retrieved_content", [])
                
                logger.info(f"LangGraph reasoning completed with confidence: {current_confidence}")
            else:
                # 回退到原始实现
                while session_state.iteration_count < session_state.max_iterations:
                    session_state.iteration_count += 1
                    logger.info(f"Starting iteration {session_state.iteration_count} of {session_state.max_iterations}, remaining questions: {session_state.remaining_questions}")
                    
                    # 构建当前轮次的推理提示
                    current_questions = session_state.remaining_questions[:2]  # 每次处理最多2个问题
                    questions_str = "\n".join([f"- {q}" for q in current_questions])
                    
                    # 检查是否需要使用指南
                    use_guideline = len(session_state.remaining_questions) > 0
                    guideline_reason = f"需要解答以下问题：{', '.join(current_questions)}"
                    
                    # 构建推理提示
                    reasoning_prompt = self._build_rag_reasoning_prompt(
                        session_state.patient_info, 
                        session_state.similar_cases, 
                        diagnosis_completeness, 
                        # rule_filtered_stages, 
                        use_guideline, 
                        guideline_reason
                    )
                    
                    # 添加历史对话到提示，控制长度
                    if session_state.conversation_history:
                        history_str = "\n**历史对话:**\n"
                        # 只保留最近的几条对话，避免上下文过长
                        recent_history = session_state.conversation_history[-4:]  # 只保留最近4条
                        for msg in recent_history:
                            # 限制每条消息的长度
                            if len(msg) > 500:
                                msg = msg[:500] + "..."
                            history_str += f"{msg}\n"
                        reasoning_prompt += history_str

                    # 添加当前问题
                    reasoning_prompt += f"\n**当前需要解答的问题:**\n{questions_str}\n"
                    reasoning_prompt += "\n请详细解答这些问题，并评估你的置信度。如果还有未解决的问题，请明确指出。"

                    reserved_generation = int(os.getenv("RAG_REASONING_RESERVED_GENERATION_TOKENS", "2048"))
                    reasoning_prompt = self._budget_prompt_for_llm(
                        reasoning_prompt,
                        reserved_generation_tokens=reserved_generation,
                        checkpoint_ns=f"multi_round.iteration_{session_state.iteration_count}",
                    )

                    try:
                        raw_reasoning = self.llm.invoke(reasoning_prompt, max_tokens=2048)
                    except Exception as e:
                        logger.error(f"LLM调用失败: {e}")
                        raw_reasoning = ""

                    # 检查是否返回空响应或感谢信息
                    if not raw_reasoning:
                        logger.error("Multi-round reasoning failed: LLM返回空响应")
                        # 使用兜底推荐
                        recommendation = self._generate_fallback_recommendation(session_state.similar_cases)
                        cleaned_reasoning = "LLM返回空响应，使用基于相似病例的统计推荐"
                        current_confidence = 0.5
                        break

                    # 检查是否返回感谢信息而不是诊断结果
                    thanks_keywords = ["感谢", "谢谢", "指导", "指正", "理解", "价值", "细节", "今后", "诊断"]
                    thanks_count = sum(1 for keyword in thanks_keywords if keyword in raw_reasoning)
                    if thanks_count >= 3:
                        logger.error("Multi-round reasoning failed: LLM返回感谢信息而不是诊断结果")
                        # 使用兜底推荐
                        recommendation = self._generate_fallback_recommendation(session_state.similar_cases)
                        cleaned_reasoning = "LLM返回感谢信息，使用基于相似病例的统计推荐"
                        current_confidence = 0.5
                        break
                    
                    # 清理推理模型的 <think> 块，提取实际回复
                    cleaned_reasoning = _strip_think_blocks(raw_reasoning)
                    recommendation = extract_recommendation(raw_reasoning)
                    
                    # 如果 JSON 提取失败，生成基于统计的兜底推荐
                    if recommendation.get("extraction_failed"):
                        recommendation = self._generate_fallback_recommendation(session_state.similar_cases)
                        if cleaned_reasoning:
                            recommendation["reasoning"] = cleaned_reasoning
                    
                    # 计算当前置信度
                    current_confidence = recommendation.get("confidence", 0.0)
                    session_state.current_confidence = current_confidence

                    # 分析回复，判断哪些问题已解决，哪些问题仍未解决
                    resolved_questions, remaining_questions = self._analyze_question_status(current_questions, cleaned_reasoning)
                    
                    logger.info(f"Resolved questions: {resolved_questions}")
                    logger.info(f"Remaining questions: {remaining_questions}")
                    
                    logger.info(f"Iteration {session_state.iteration_count} confidence: {current_confidence}")
                    
                    # 检查是否达到置信度阈值
                    if current_confidence >= session_state.confidence_threshold:
                        logger.info(f"Confidence threshold reached ({current_confidence} >= {session_state.confidence_threshold})")
                        break
                    
                    # 分析回复，提取新的问题
                    new_questions = self._extract_new_questions(cleaned_reasoning)
                    session_state.remaining_questions = remaining_questions + new_questions
                    
                    # 去重，避免重复问题
                    session_state.remaining_questions = list(dict.fromkeys(session_state.remaining_questions))

                    # 检查是否还有新问题
                    if not new_questions and not remaining_questions:
                        logger.info("No more questions to answer")
                        break
        except Exception as e:
            logger.error(f"Multi-round reasoning failed: {e}")
            # 失败时使用兜底推荐
            recommendation = self._generate_fallback_recommendation(session_state.similar_cases)
            cleaned_reasoning = "推理过程中出现错误，使用基于相似病例的统计推荐"
            current_confidence = 0.5
        
        # 返回最终结果
        return recommendation, current_confidence, cleaned_reasoning, session_state.similar_cases
    
    def _analyze_question_status(self, current_questions: List[str], reasoning_text: str) -> tuple:
        """
        分析问题状态，判断哪些问题已解决，哪些问题仍未解决
        """
        resolved_questions = []
        remaining_questions = []
        
        # 关键词列表，用于判断问题是否已解决
        resolved_keywords = ["已解决", "已明确", "可以确定", "根据以上分析", "综上所述", "因此", "所以"]
        unresolved_keywords = ["不确定", "需要更多信息", "无法确定", "需要进一步", "可能需要", "还需要"]
        
        for question in current_questions:
            # 检查问题是否在推理文本中被提及
            question_lower = question.lower()
            reasoning_lower = reasoning_text.lower()
            
            # 检查是否包含问题中的关键词
            question_keywords = [word for word in question.split() if len(word) > 2]
            mentioned = any(keyword in reasoning_lower for keyword in question_keywords)
            
            # 检查是否包含解决或未解决的关键词
            resolved = mentioned and any(keyword in reasoning_text for keyword in resolved_keywords)
            unresolved = any(keyword in reasoning_text for keyword in unresolved_keywords)
            
            if resolved:
                resolved_questions.append(question)
            else:
                remaining_questions.append(question)
        
        return resolved_questions, remaining_questions

    def _generate_initial_questions(self, query_patient: dict, selected_cases: list) -> List[str]:
        """
        让LLM根据病人信息、相似病例和指南目录生成初始问题
        
        Args:
            query_patient: 病人信息
            selected_cases: 相似病例列表
            
        Returns:
            List[str]: LLM生成的问题列表
        """
        # 读取指南文件内容
        guideline_content = self._read_guideline_file()

        # logger.info(f"_generate_initial_questions: Read guideline content of {guideline_content}")
        # logger.info(f"_generate_initial_questions: Guideline content length: {len(guideline_content)}")

        # 提取指南目录
        guideline_toc = self._extract_guideline_toc(guideline_content)
        
        # 构建病例摘要
        case_summaries = []
        for i, case in enumerate(selected_cases, 1):
            c_sex = _safe_decode(case.get('sex'), SEX_DECODE)
            c_loc = _safe_decode(case.get('location'), LOCATION_DECODE)
            c_diff = _safe_decode(case.get('differentiation'), DIFF_DECODE)
            c_lauren = _safe_decode(case.get('lauren'), LAUREN_DECODE)
            c_t = _safe_decode(case.get('t_stage'), T_STAGE_DECODE)
            c_n = _safe_decode(case.get('n_stage'), N_STAGE_DECODE)
            c_m = _safe_decode(case.get('m_stage'), M_STAGE_DECODE)
            
            summary = f"病例{i}（相似度: {case.get('similarity', '?')}）: "
            summary += f"性别: {c_sex}, 年龄: {case.get('age', '?')}岁, "
            summary += f"肿瘤: 长径{case.get('tumor_length', '?')}cm × 厚径{case.get('tumor_thickness', '?')}cm, "
            summary += f"位置: {c_loc}, 分化: {c_diff}, Lauren: {c_lauren}, "
            summary += f"分期: {c_t} {c_n} {c_m}"
            case_summaries.append(summary)
        

        # - 分化程度: {_safe_decode(query_patient.get('differentiation'), DIFF_DECODE)}
        # - Lauren分型: {_safe_decode(query_patient.get('lauren'), LAUREN_DECODE)}

        # 构建提示
        prompt = f"""
        你是一位胃癌病理诊断专家。现在有一个新患者需要诊断，我们已经选择了5个相似病例。

        **新患者信息:**
        - ID: {query_patient.get('patient_id', 'unknown')}
        - 性别: {_safe_decode(query_patient.get('sex'), SEX_DECODE)} | 年龄: {query_patient.get('age', '未知')}岁
        - 肿瘤大小: 长径{query_patient.get('tumor_length', '?')}cm × 厚径{query_patient.get('tumor_thickness', '?')}cm
        - 超声位置: {_safe_decode(query_patient.get('location'), LOCATION_DECODE)}
        - CEA: {'阳性' if query_patient.get('cea') == 1 else '阴性'}
        - CA199: {'阳性' if query_patient.get('ca199') == 1 else '阴性'}
        - 超声报告: {_clean_pathology(query_patient.get('ultrasound_report', '无'))}
        """
        
        # 添加图像特征信息
        if 'texture' in query_patient or 'morphology' in query_patient or 'physical' in query_patient:
            prompt += """
        **图像特征:**
        """
            
        if 'morphology' in query_patient:
            morphology = query_patient['morphology']
            prompt += f"- 形态特征: {morphology}\n"
            
        if 'physical' in query_patient:
            physical = query_patient['physical']
            prompt += f"- 物理特征: {physical}\n"
            
        if 'texture' in query_patient:
            texture = query_patient['texture']
            prompt += f"- 纹理特征: {texture}\n"
            
        prompt += """

        **选择的5个相似病例:**
        """
        
        for summary in case_summaries:
            prompt += f"- {summary}\n"
        
        prompt += f"""

**胃癌分期特点总结文件的标题目录:**
{guideline_toc}

**任务:**
基于新患者信息、相似病例和指南目录，列出你需要了解的额外信息或无法准确判断的疑问。这些问题应该与指南目录相关，以便后续进行针对性检索。

**输出格式:**
请以分条形式列出问题，每个问题占一行，例如：
1. 如何根据肿瘤大小判断T分期？
2. 淋巴结转移数量如何影响N分期？
3. 远处转移的判断标准是什么？

**注意:**
- 问题应该具体且与胃癌分期相关
- 问题应该基于指南目录中的内容
- 不要输出任何其他内容，只需要列出问题
"""
        
        try:
            response = self.llm.invoke(prompt, max_tokens=300)
            # 提取问题列表
            lines = response.strip().split('\n')
            questions = []
            
            for line in lines:
                line = line.strip()
                # 移除序号和标点
                line = re.sub(r'^\d+\.', '', line).strip()
                line = re.sub(r'^-\s*', '', line).strip()
                if line and len(line) > 5 and '?' in line:
                    questions.append(line)
            
            # 确保至少有一个问题
            if not questions:
                questions = ["如何根据患者信息判断T分期？"]
            
            logger.info(f"Generated initial questions: {questions}")
            return questions
        except Exception as e:
            logger.error(f"Failed to generate initial questions: {e}")
            # 失败时返回默认问题
            return ["如何根据患者信息判断T分期？"]
    
    def _extract_new_questions(self, reasoning_text: str) -> List[str]:
        """
        从推理文本中提取新的问题
        
        Args:
            reasoning_text: 推理文本
            
        Returns:
            List[str]: 提取的新问题列表
        """
        questions = []
        lines = reasoning_text.split('\n')
        
        for line in lines:
            line = line.strip()
            if '?' in line and len(line) > 5:
                # 提取以问号结尾的句子作为问题
                questions.append(line)
        
        return questions
    
    def _generate_fallback_recommendation(self, similar_cases: list) -> dict:
        """
        生成基于相似病例的兜底推荐
        
        Args:
            similar_cases: 相似病例列表
            
        Returns:
            dict: 兜底推荐结果
        """
        logger.warning("Generating fallback recommendation based on similar cases")
        if not similar_cases:
            return {"recommended_t_stage": "未知", "confidence": 0.0}
        
        # 统计T分期
        t_stages = [case.get('t_stage') for case in similar_cases if case.get('t_stage') is not None]
        t_stages = [s for s in t_stages if s is not None]
        
        if not t_stages:
            return {"recommended_t_stage": "未知", "confidence": 0.0}
        
        # 计算众数
        from collections import Counter
        counter = Counter(t_stages)
        most_common_t = counter.most_common(1)[0][0]
        confidence = round(counter[most_common_t] / len(t_stages), 2)
        
        return {
            "recommended_t_stage": T_STAGE_DECODE.get(most_common_t, "未知"),
            "confidence": confidence,
            "reasoning": f"基于相似病例的统计分析，推荐T分期为{T_STAGE_DECODE.get(most_common_t, '未知')}，置信度{confidence}"
        }
    
    def _build_rag_reasoning_prompt(self, patient_info, similar_cases, diagnosis_completeness, use_guideline, guideline_reason):
        """
        构建RAG推理提示，优先使用 Contrastive CoT Prompt。

        Args:
            patient_info: 患者信息
            similar_cases: 相似病例
            diagnosis_completeness: 诊断数据完整度
            use_guideline: 是否使用指南
            guideline_reason: 使用指南的原因

        Returns:
            str: 构建的提示
        """
        # 构建患者基本信息部分
        patient_info_str = _build_patient_info_section(patient_info)

        # 构建相似病例部分
        cases_section = self._build_similar_cases_section(similar_cases)

        # 构建图像特征部分
        image_features_section = _format_image_features_for_prompt(patient_info)

        # 构建指南部分（如果需要）
        guideline_section = ""
        if use_guideline:
            guideline_content = self._read_guideline_file()
            if guideline_content:
                guideline_section = "## 参考指南信息\n\n"
                guideline_section += self._extract_relevant_guideline_content(guideline_content, guideline_reason)
                guideline_section += "\n\n"

        # 获取标准分期锚点病例
        standard_t1, standard_t3 = self._get_standard_stage_cases()

        # 构建标准病例部分
        def _format_standard_case(case: dict) -> str:
            if not case:
                return "无标准病例数据"
            return f"""- 患者ID: {case.get('patient_id', '?')}
- 肿瘤大小: 长径 {case.get('tumor_length', '?')}cm × 厚径 {case.get('tumor_thickness', '?')}cm
- T 分期: {case.get('t_stage', '?')}
- 超声报告: {case.get('ultrasound_report', '无')}
- 备注: {case.get('note', '')}"""

        standard_t1_str = _format_standard_case(standard_t1)
        standard_t3_str = _format_standard_case(standard_t3)

        try:
            # 优先尝试使用修正后的 Contrastive CoT Prompt V3
            prompt = RAG_WITH_CONTRASTIVE_COT_PROMPT_V3.format(
                patient_info=patient_info_str,
                similar_cases=cases_section,
                standard_t1_case=standard_t1_str,
                standard_t3_case=standard_t3_str,
                image_features_section=image_features_section,
                diagnosis_completeness=diagnosis_completeness,
                guideline_section=guideline_section
            )
        except KeyError as e:
            logger.warning(f"Contrastive CoT Prompt V3 formatting failed: {e}, falling back to V2")
            try:
                # 回退到 Contrastive CoT Prompt V2
                prompt = RAG_WITH_CONTRASTIVE_COT_PROMPT_V2.format(
                    patient_info=patient_info_str,
                    similar_cases=cases_section,
                    standard_t1_case=standard_t1_str,
                    standard_t3_case=standard_t3_str,
                    image_features_section=image_features_section,
                    diagnosis_completeness=diagnosis_completeness,
                    guideline_section=guideline_section
                )
            except KeyError as e:
                logger.warning(f"Contrastive CoT Prompt V2 formatting failed: {e}, falling back to regular CoT prompt")
                try:
                    # 回退到 RAG_WITH_IMAGE_FEATURES_COT_PROMPT
                    prompt = RAG_WITH_IMAGE_FEATURES_COT_PROMPT.format(
                        patient_info=patient_info_str,
                        similar_cases=cases_section,
                        image_features_section=image_features_section,
                        diagnosis_completeness=diagnosis_completeness,
                        guideline_section=guideline_section
                    )
                except KeyError:
                    # 如果都失败，回退到自定义构建
                    logger.warning("All prompt templates failed, falling back to custom prompt")
                    prompt = self._build_fallback_rag_prompt(
                        patient_info, similar_cases, diagnosis_completeness,
                        use_guideline, guideline_reason,
                        patient_info_str, cases_section, image_features_section
                    )

        return prompt

    def _build_similar_cases_section(self, similar_cases: list) -> str:
        """
        构建相似病例部分的字符串。

        Args:
            similar_cases: 相似病例列表

        Returns:
            格式化后的相似病例字符串
        """
        if not similar_cases:
            return "无相似病例数据。"

        cases_str = "## 相似病例参考\n\n"
        for i, case in enumerate(similar_cases, 1):
            cases_str += f"### 病例 {i} (相似度: {case.get('similarity', '?'):.3f})\n"
            cases_str += f"- **性别**: {_safe_decode(case.get('sex'), SEX_DECODE)}\n"
            cases_str += f"- **年龄**: {case.get('age', '?')}岁\n"
            cases_str += f"- **肿瘤大小**: 长径 {case.get('tumor_length', '?')}cm × 厚径 {case.get('tumor_thickness', '?')}cm\n"
            cases_str += f"- **位置**: {_safe_decode(case.get('location'), LOCATION_DECODE)}\n"
            cases_str += f"- **已验证分期**: {_safe_decode(case.get('t_stage'), T_STAGE_DECODE)} {_safe_decode(case.get('n_stage'), N_STAGE_DECODE)} {_safe_decode(case.get('m_stage'), M_STAGE_DECODE)}\n"
            if case.get('ultrasound_report'):
                cases_str += f"- **超声报告**: {_clean_pathology(str(case.get('ultrasound_report')))}\n"
            cases_str += "\n"

        return cases_str

    def _build_fallback_rag_prompt(
        self,
        patient_info: dict,
        similar_cases: list,
        diagnosis_completeness: float,
        use_guideline: bool,
        guideline_reason: str,
        patient_info_str: str,
        cases_section: str,
        image_features_section: str
    ) -> str:
        """
        当 RAG_WITH_IMAGE_FEATURES_PROMPT 不可用时的兜底 prompt 构建方法。

        Args:
            各种输入参数

        Returns:
            格式化后的 prompt 字符串
        """
        # 分化程度和Lauren分型注释保留，以便后续可能使用
        # - 分化程度: {_safe_decode(patient_info.get('differentiation'), DIFF_DECODE)}
        # - Lauren分型: {_safe_decode(patient_info.get('lauren'), LAUREN_DECODE)}

        # 构建患者信息字符串（兜底版本）
        patient_str = f"""**患者基本信息:**
- 性别: {_safe_decode(patient_info.get('sex'), SEX_DECODE)}
- 年龄: {patient_info.get('age', '未知')}岁
- 肿瘤大小: 长径{patient_info.get('tumor_length', '?')}cm × 厚径{patient_info.get('tumor_thickness', '?')}cm
- 位置: {_safe_decode(patient_info.get('location'), LOCATION_DECODE)}
- CEA: {'阳性' if patient_info.get('cea') == 1 else '阴性'}
- CA199: {'阳性' if patient_info.get('ca199') == 1 else '阴性'}
- 超声报告: {_clean_pathology(patient_info.get('ultrasound_report', '无'))}
"""

        # 构建相似病例字符串（兜底版本）
        cases_str = "**相似病例:**\n"
        for i, case in enumerate(similar_cases, 1):
            cases_str += f"""
病例{i}（相似度: {case.get('similarity', '?')}）:
- 性别: {_safe_decode(case.get('sex'), SEX_DECODE)}
- 年龄: {case.get('age', '?')}岁
- 肿瘤大小: 长径{case.get('tumor_length', '?')}cm × 厚径{case.get('tumor_thickness', '?')}cm
- 位置: {_safe_decode(case.get('location'), LOCATION_DECODE)}
- 分期: {_safe_decode(case.get('t_stage'), T_STAGE_DECODE)} {_safe_decode(case.get('n_stage'), N_STAGE_DECODE)} {_safe_decode(case.get('m_stage'), M_STAGE_DECODE)}
"""

        # 构建完整 prompt
        prompt = f"""你是一位经验丰富的胃癌专科医师和超声影像专家。你的任务是结合患者临床信息、相似病例以及超声图像特征进行综合分析，推断患者的 TNM 分期。

{patient_str}

{image_features_section}

{cases_str}

**诊断数据完整度:** {diagnosis_completeness:.2f}

{'**使用指南原因:** ' + guideline_reason if use_guideline else '**不使用指南**'}

## 图像特征解读指南

当提供了图像特征时，请按照以下指南进行分析：

### 形态学特征 (Morphology Features) - [aspect_ratio, circularity, irregularity, solidity, size_norm]
- **aspect_ratio** (宽高比): 值越高表示肿瘤形状越不规则、越长条状
  * T1-T2 期通常 0.2-0.4，进展期可能更高
- **circularity** (圆形度): 值越高 (接近 1) 表示肿瘤轮廓越接近正圆形
  * T1-T2 期较规则，常 >0.25；T3-T4 期边界浸润时降低
- **irregularity** (不规则度): 值越高表示边界越不平整、呈分叶状或蟹足样浸润
  * T1-T2 期多为 1.0-1.8；T3-T4 期常见 >1.8
- **solidity** (坚实度): 值越低表示肿瘤内部凹陷或不规则程度越高
  * T1-T2 期常 >0.7；进展期可能降至 0.6-0.7
- **size_norm** (归一化尺寸): 趋势：T1<T2<T3<T4a<T4b

### 物理特征 (Physical Features) - [echo_category, echo_diff, inside_mean, length, thickness]
- **echo_category** (回声类别): 0=低回声, 1=等回声, 2=高回声
  * 胃癌多为低回声肿块
- **echo_diff** (回声差异): 值越高 (>0.15) 提示边界较清晰，多见于早期
  * 值越低 (<0.1) 提示浸润性生长，边界模糊
- **inside_mean** (内部均值): 肿瘤区域内灰度均值
- **length** (肿瘤长度，归一化)
- **thickness** (肿瘤厚度，归一化) → **这是判断 T 分期的最关键指标！**
  * T1: ≤ 0.1 (≤0.5cm)
  * T2: 0.1-0.4 (0.5-2cm)
  * T3: 0.4-0.7 (2-3.5cm)
  * T4a: 0.7-0.8 (3.5-4cm)
  * T4b: ≥0.8 (≥4cm)

### 纹理特征 (Texture Features) - [mean, variance, entropy, contrast, correlation, energy]
- **mean** (像素均值): 肿瘤区域平均灰度值
- **variance** (方差): 值越低表示内部回声均匀，见于分化较好肿瘤
  * T1-T2 常较低 (<0.02)；T3-T4 因坏死/出血而升高
- **entropy** (熵): 纹理复杂性度量
- **contrast** (对比度): **关键区分点** - T1 明显高于其他期
  * T1: ~0.001-0.003 (低对比，均匀边界)
  * T2-T4b: 逐期递减至 ~0.0006 (高对比，复杂边界)
  * 趋势：T1>T2>T3>T4a>T4b
- **correlation** (相关性): 像素间线性关系
- **energy** (能量): T1 最高 (~0.185)；T2-T4b 逐渐降低至 ~0.07
  * 趋势：T1>>T2≈T3≈T4a>T4b

## TNM 分期病理定义 (参考 AJCC 第 8 版)

| 分期 | 病理定义 | 典型超声特征 |
|------|----------|--------------|
| **T1** | 侵犯黏膜固有层、黏膜肌层或黏膜下层 | • thickness 小 (norm≤0.1)<br>• circularity>0.25,边界清<br>• contrast最低 (≈0.0015)<br>• energy 最高 (>0.15) |
| **T2** | 侵犯固有肌层 | • thickness 中等 (norm 0.1-0.4)<br>• 保持较圆形状<br>• 回声均匀<br>• 边界较清晰 |
| **T3** | 穿透固有肌层达浆膜下层 | • thickness 增大 (norm 0.4-0.7)<br>• 形状开始不规则<br>• boundary 浸润征象<br>• internal heterogeneity↑ |
| **T4a** | 穿透浆膜层 (脏层腹膜) | • thickness 大 (norm 0.7-0.8)<br>• boundary 极不清<br>• 声影消失征<br>• solidity<0.7 |
| **T4b** | 直接侵犯邻近结构 | • thickness 最大 (norm≥0.8)<br>• most irregular shape<br>• 与邻近器官界面消失<br>• contrast 最低 |

## 系统性推理步骤

请按以下步骤进行综合分析：

### Step 1: 分析查询患者的临床特征
- 年龄、性别、肿瘤位置、肿瘤大小（长径×厚径）
- CEA/CA199 标志物状态
- 超声报告描述

### Step 2: 参考相似病例
- 分析相似病例的分期分布
- 比较查询患者与相似病例的特征异同
- 评估相似病例的分期一致性

### Step 3: 评估图像特征（如有）
1. **肿瘤厚度（最主要指标）**: 根据 thickness_norm 初步判断倾向
2. **边界规则性**: circularity 和 irregularity 支持早期还是进展期
3. **纹理特征模式**: contrast 和 energy 符合哪个阶段的特点

### Step 4: 综合判断
结合临床信息、相似病例和图像特征（如有），给出最可能的 TNM 分期及置信度。

**T N M 含义：**
- T（Tumor）：原发肿瘤侵透胃壁有多深
- N（Node）：区域淋巴结有没有转移、有几个
- M（Metastasis）：远处器官有没有转移（肝、肺、腹腔等）

**任务:**
**重要任务:**
你的唯一任务是根据提供的信息进行胃癌分期诊断，并严格以JSON格式返回诊断结果。

**诊断要求:**
1. 仔细分析患者信息、相似病例和图像特征（如有）
2. 按照系统性推理步骤进行分析
3. {"参考指南信息" if use_guideline else "基于现有信息"}进行分期诊断
4. 评估你的诊断置信度（0-1）
5. 必须以JSON格式返回结果，包含以下字段：
   - recommended_t_stage: 推荐的T分期
   - recommended_n_stage: 推荐的N分期
   - recommended_m_stage: 推荐的M分期
   - reasoning: 诊断推理过程，简要说明为什么推荐这个分期，不要在推理中用“” ""!
   - confidence: 诊断置信度
   - image_features_analysis: 图像特征分析结果（如有），包含 primary_factors 和 evidence_summary

**严格输出要求:**
- 只输出JSON格式的结果，不要输出任何其他文本
- 确保JSON格式正确，可直接被解析
- 不要添加任何解释性文本或感谢信息
- 不要包含任何对话式内容

**示例输出格式:**
{{
  "recommended_t_stage": "T3",
  "recommended_n_stage": "N0",
  "recommended_m_stage": "M0",
  "reasoning": "根据患者信息和相似病例分析...",
  "confidence": 0.85,
  "image_features_analysis": {{
    "primary_factors": ["tumor_thickness_indicates_stage_X", "boundary_irregularity_supports_invasion", "texture_contrast_pattern_matches_TY"],
    "evidence_summary": "thickness_norm=X.XX matches T3 pattern; circularity=X.XX and irregularity=X.XX suggest...; contrast=X.XXXX and energy=X.XXX indicate..."
  }}
}}

**注意**：如果没有提供图像特征，`image_features_analysis` 字段可以省略或设为 null。
"""
        return prompt