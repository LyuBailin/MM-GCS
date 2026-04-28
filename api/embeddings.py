"""
Module: embeddings.py
Description: Unified text embedding interface supporting local models and OpenAI API.

Supported modes:
1. Local model (default): sentence-transformers/all-MiniLM-L6-v2
2. OpenAI API (optional): text-embedding-3-small or text-embedding-3-large

Usage:
    from api.embeddings import embed_texts
    embeddings = embed_texts(["text1", "text2"])

    # Switch to OpenAI mode
    from api.embeddings import set_embedding_provider
    set_embedding_provider('openai', model='text-embedding-3-small')
    embeddings = embed_texts(["text1", "text2"])
"""

import logging
import os
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# 全局嵌入提供者配置
_embedding_provider = 'local'
_embedding_model = 'all-MiniLM-L6-v2'
_text_embed_model = None
_openai_client = None
_hashing_vectorizer = None
_force_hashing_warned = False
_fallback_warned = False

# 嵌入维度常量
EMBEDDING_DIMS = {
    'all-MiniLM-L6-v2': 384,
    'text-embedding-3-small': 1536,
    'text-embedding-3-large': 3072,
    'hashing': 384,
}


def set_embedding_provider(provider: str, model: Optional[str] = None):
    """
    设置嵌入提供者
    
    Args:
        provider: 'local' 或 'openai'
        model: 模型名称 (对于 local: 'all-MiniLM-L6-v2' 等; 对于 openai: 'text-embedding-3-small' 等)
    """
    global _embedding_provider, _embedding_model, _text_embed_model, _openai_client
    
    _embedding_provider = provider
    
    if provider == 'local':
        if model is None:
            model = 'all-MiniLM-L6-v2'
        _embedding_model = model
        _text_embed_model = None  # 延迟加载
        _openai_client = None
        logger.info(f"设置嵌入提供者为本地模型: {model}")
        
    elif provider == 'openai':
        if model is None:
            model = 'text-embedding-3-small'
        _embedding_model = model
        _text_embed_model = None
        # 初始化 OpenAI 客户端
        try:
            from openai import OpenAI
            api_key = os.getenv('OPENAI_API_KEY')
            if not api_key:
                raise ValueError("OPENAI_API_KEY 环境变量未设置")
            _openai_client = OpenAI(api_key=api_key)
            logger.info(f"设置嵌入提供者为 OpenAI 模型: {model}")
        except ImportError:
            raise ImportError("需要安装 openai 库来使用 OpenAI 嵌入")
    elif provider == 'hashing':
        # Fully offline fallback embedding (no model downloads)
        _embedding_model = 'hashing'
        _text_embed_model = None
        _openai_client = None
        logger.info("设置嵌入提供者为 hashing（离线特征哈希嵌入）")
    else:
        raise ValueError(f"不支持的嵌入提供者: {provider}")


def _load_local_model():
    """延迟加载本地嵌入模型"""
    global _text_embed_model
    if _text_embed_model is None:
        try:
            from sentence_transformers import SentenceTransformer
            logger.info(f"加载本地嵌入模型: {_embedding_model}")
            # Optional: avoid network by forcing local-only load
            local_files_only = os.getenv("EMBEDDING_LOCAL_FILES_ONLY", "false").strip().lower() in ("1", "true", "yes", "y", "on")
            if local_files_only:
                try:
                    _text_embed_model = SentenceTransformer(_embedding_model, local_files_only=True)
                except TypeError:
                    # Older versions may not support local_files_only kwarg
                    _text_embed_model = SentenceTransformer(_embedding_model)
            else:
                _text_embed_model = SentenceTransformer(_embedding_model)
        except ImportError:
            raise ImportError("需要安装 sentence-transformers 库来使用本地嵌入模型")
    return _text_embed_model


def _embed_hashing(texts: List[str]) -> np.ndarray:
    """Offline embedding via feature hashing (char n-grams), deterministic and fast.

    This is a fallback to keep the system runnable when transformer models
    are unavailable (e.g., no network / no cached model).
    """
    global _hashing_vectorizer
    dim = int(os.getenv("HASHING_EMBED_DIM", str(EMBEDDING_DIMS.get("hashing", 384))))

    if not texts:
        return np.zeros((0, dim), dtype=np.float32)
    if all(not (t or "").strip() for t in texts):
        return np.zeros((len(texts), dim), dtype=np.float32)

    if _hashing_vectorizer is None:
        from sklearn.feature_extraction.text import HashingVectorizer

        _hashing_vectorizer = HashingVectorizer(
            n_features=dim,
            alternate_sign=False,
            analyzer="char",
            ngram_range=(2, 4),
            norm=None,
        )

    valid_texts = [t.strip() if t else "" for t in texts]
    X = _hashing_vectorizer.transform(valid_texts)
    arr = X.toarray().astype(np.float32)
    # L2 normalize
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    arr = arr / norms
    return arr


def _embed_local(texts: List[str]) -> np.ndarray:
    """使用本地模型生成嵌入"""
    global _force_hashing_warned, _fallback_warned
    if os.getenv("EMBEDDING_FORCE_HASHING", "false").strip().lower() in ("1", "true", "yes", "y", "on"):
        if not _force_hashing_warned:
            logger.warning("EMBEDDING_FORCE_HASHING enabled; using hashing embedding fallback.")
            _force_hashing_warned = True
        return _embed_hashing(texts)

    try:
        model = _load_local_model()
    except Exception as e:
        fallback = os.getenv("EMBEDDING_FALLBACK", "hashing").strip().lower()
        if fallback == "hashing":
            if not _fallback_warned:
                logger.warning("本地嵌入模型加载失败，将使用 hashing 兜底嵌入: %s", e)
                _fallback_warned = True
            return _embed_hashing(texts)
        raise
    
    # 处理空文本列表
    if not texts or all(not t.strip() for t in texts):
        dim = EMBEDDING_DIMS.get(_embedding_model, 384)
        return np.zeros((len(texts), dim), dtype=np.float32)
    
    # 过滤和处理空文本
    valid_texts = [t.strip() if t else "" for t in texts]
    
    embeddings = model.encode(valid_texts, convert_to_numpy=True)
    if embeddings.ndim == 1:
        embeddings = embeddings.reshape(1, -1)
    
    return embeddings.astype(np.float32)


def _embed_openai(texts: List[str]) -> np.ndarray:
    """使用 OpenAI API 生成嵌入"""
    if _openai_client is None:
        raise RuntimeError("OpenAI 客户端未初始化，请先调用 set_embedding_provider('openai')")
    
    # 处理空文本列表
    if not texts or all(not t.strip() for t in texts):
        dim = EMBEDDING_DIMS.get(_embedding_model, 1536)
        return np.zeros((len(texts), dim), dtype=np.float32)
    
    # 过滤和处理空文本
    valid_texts = [t.strip() if t else "" for t in texts]
    
    try:
        response = _openai_client.embeddings.create(
            input=valid_texts,
            model=_embedding_model
        )
        
        # 按原始顺序整理嵌入
        embeddings = [None] * len(valid_texts)
        for item in response.data:
            embeddings[item.index] = item.embedding
        
        embeddings_array = np.array(embeddings, dtype=np.float32)
        return embeddings_array
    except Exception as e:
        logger.error(f"OpenAI 嵌入请求失败: {e}")
        raise


def embed_texts(texts: List[str]) -> np.ndarray:
    """
    将文本列表转换为嵌入向量
    
    Args:
        texts: 文本列表
        
    Returns:
        numpy array，形状为 (len(texts), embedding_dim)
        如果文本为空，返回零向量
    """
    if not texts:
        dim = EMBEDDING_DIMS.get(_embedding_model, 384)
        return np.zeros((0, dim), dtype=np.float32)
    
    if _embedding_provider == 'local':
        return _embed_local(texts)
    elif _embedding_provider == 'openai':
        return _embed_openai(texts)
    elif _embedding_provider == 'hashing':
        return _embed_hashing(texts)
    else:
        raise ValueError(f"未知的嵌入提供者: {_embedding_provider}")


def get_embedding_dim() -> int:
    """获取当前嵌入维度"""
    if _embedding_provider == "hashing":
        return int(os.getenv("HASHING_EMBED_DIM", str(EMBEDDING_DIMS.get("hashing", 384))))
    return EMBEDDING_DIMS.get(_embedding_model, 384)


def get_embedding_model_name() -> str:
    """获取当前嵌入模型名称"""
    return _embedding_model


def get_embedding_provider() -> str:
    """获取当前嵌入提供者"""
    return _embedding_provider


# 初始化默认提供者（本地）
try:
    env_provider = os.getenv("EMBEDDING_PROVIDER", "").strip().lower()
    env_model = os.getenv("EMBEDDING_MODEL")
    if env_provider:
        set_embedding_provider(env_provider, model=env_model)
    else:
        set_embedding_provider('local')
except Exception as e:
    logger.warning(f"初始化本地嵌入模型失败: {e}，将在首次调用时尝试加载")
