"""Evaluate retrieval quality: precision@k, recall@k, MAP, MRR, NDCG.

Usage: python3 scripts/evaluate_retrieval.py
Reads `data/retrieval_eval.jsonl` and writes `outputs/evaluation_results.json`.
"""
from __future__ import annotations
import json
import math
import statistics
from typing import Dict, List
from pathlib import Path

# 导入 RAGReasoningEngine 用于评估 BM25 重排、多样性过滤和 LLM 推理
import sys
import os

# Retrieval evaluation does not require LangGraph/guide vectorization; disable by default
# to avoid unnecessary model downloads during metric runs.
# os.environ.setdefault("RAG_ENABLE_LANGGRAPH", "true")

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from api.vector_db import PatientVectorDB

try:
    from api.rag_reasoning import RAGReasoningEngine
except ImportError as e:
    print(f"Error importing RAGReasoningEngine: {e}")
    RAGReasoningEngine = None
    print("Warning: RAGReasoningEngine not available. Some evaluations will be skipped.")


def precision_recall_at_k(retrieved: List[str], relevant: set, k: int) -> (float, float):
    topk = retrieved[:k]
    rel_count = sum(1 for d in topk if d in relevant)
    precision = rel_count / k if k > 0 else 0.0
    recall = rel_count / len(relevant) if len(relevant) > 0 else 0.0
    return precision, recall


def average_precision_at_k(retrieved: List[str], relevant: set, k: int) -> float:
    ap_sum = 0.0
    rel_found = 0
    for i, doc in enumerate(retrieved[:k], start=1):
        if doc in relevant:
            rel_found += 1
            ap_sum += rel_found / i
    denom = min(len(relevant), k)
    return ap_sum / denom if denom > 0 else 0.0


def reciprocal_rank(retrieved: List[str], relevant: set) -> float:
    for i, doc in enumerate(retrieved, start=1):
        if doc in relevant:
            return 1.0 / i
    return 0.0


def dcg_at_k(retrieved: List[str], relevant_scores: Dict[str, int], k: int) -> float:
    dcg = 0.0
    for i, doc in enumerate(retrieved[:k], start=1):
        rel = relevant_scores.get(doc, 0)
        denom = math.log2(i + 1)
        dcg += (2 ** rel - 1) / denom
    return dcg


def ndcg_at_k(retrieved: List[str], relevant_scores: Dict[str, int], k: int) -> float:
    dcg = dcg_at_k(retrieved, relevant_scores, k)
    ideal = sorted(relevant_scores.values(), reverse=True)
    idcg = 0.0
    for i, rel in enumerate(ideal[:k], start=1):
        idcg += (2 ** rel - 1) / math.log2(i + 1)
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_query(entry: dict, topk_list=(1, 3, 5, 10)) -> dict:
    retrieved = entry.get("retrieved_ids", [])
    relevant = set(entry.get("relevant_ids", []))
    relevant_scores = entry.get("relevance_scores", {})
    out = {
        "query_id": entry.get("query_id"),
        "query_patient_id": entry.get("query_patient_id"),
        "num_relevant_total": len(relevant)
    }
    for k in topk_list:
        p, r = precision_recall_at_k(retrieved, relevant, k)
        out[f"precision@{k}"] = p
        out[f"recall@{k}"] = r
    out["AP"] = average_precision_at_k(retrieved, relevant, max(topk_list))
    out["RR"] = reciprocal_rank(retrieved, relevant)
    for k in topk_list:
        out[f"nDCG@{k}"] = ndcg_at_k(retrieved, relevant_scores, k)
    return out


def evaluate_all(entries: List[dict], topk_list=(1, 3, 5, 10)) -> dict:
    results_per_query = []
    accum = {k: {"precisions": [], "recalls": [], "ndcgs": []} for k in topk_list}
    aps = []
    rrs = []
    for e in entries:
        res = evaluate_query(e, topk_list)
        results_per_query.append(res)
        for k in topk_list:
            accum[k]["precisions"].append(res[f"precision@{k}"])
            accum[k]["recalls"].append(res[f"recall@{k}"])
            accum[k]["ndcgs"].append(res[f"nDCG@{k}"])
        aps.append(res["AP"])
        rrs.append(res["RR"])

    summary = {"per_query": results_per_query, "aggregates": {}}
    for k in topk_list:
        summary["aggregates"][f"precision@{k}"] = statistics.mean(accum[k]["precisions"]) if accum[k]["precisions"] else 0.0
        summary["aggregates"][f"recall@{k}"] = statistics.mean(accum[k]["recalls"]) if accum[k]["recalls"] else 0.0
        summary["aggregates"][f"nDCG@{k}"] = statistics.mean(accum[k]["ndcgs"]) if accum[k]["ndcgs"] else 0.0
    summary["aggregates"]["MAP"] = statistics.mean(aps) if aps else 0.0
    summary["aggregates"]["MRR"] = statistics.mean(rrs) if rrs else 0.0
    return summary


def load_jsonl(path: Path) -> List[dict]:
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def evaluate_retrieval_and_diagnosis(entries: List[dict], topk_list=(1, 3, 5, 10)) -> dict:
    """评估检索结果和 LLM 诊断推理"""
    if RAGReasoningEngine is None:
        return {"error": "RAGReasoningEngine not available"}
    
    engine = RAGReasoningEngine()

    # Initialize vector DB
    print("Initializing vector DB...")
    vector_db = PatientVectorDB()
    
    # 检索评估结果
    retrieval_results = []
    accum = {k: {"precisions": [], "recalls": [], "ndcgs": []} for k in topk_list}
    aps = []
    rrs = []
    
    # LLM 诊断评估结果
    diagnosis_results = []
    t_correct = 0
    n_correct = 0
    m_correct = 0
    tnm_correct = 0
    total = 0
    
    # 评估前 25 个查询
    limited_entries = entries
    print(f"Evaluating {len(limited_entries)} queries for retrieval and diagnosis...")
    
    for entry in limited_entries:
        query_patient_id = entry.get("query_patient_id")
        query_patient = entry.get("query_patient")
        query_patient = vector_db._convert_json_patient(query_patient)
        query_patient['patient_id'] = entry.get("query_patient_id")
        
        try:
            # 执行带有 BM25 重排和多样性过滤的检索
            rag_report = engine.retrieve_and_reason(
                query_patient=query_patient,
                k=max(topk_list),
                use_bm25=True,
                diversity_alpha=0.3
            )
            
            # 提取检索结果
            retrieved = [str(c.get("patient_id")) for c in rag_report.similar_cases]
            print(retrieved)
            relevant = set(entry.get("relevant_ids", []))
            relevant_scores = entry.get("relevance_scores", {})
            
            # 计算检索评估指标
            retrieval_res = {
                "query_id": entry.get("query_id"),
                "query_patient_id": query_patient_id,
                "num_relevant_total": len(relevant)
            }
            
            for k in topk_list:
                p, r = precision_recall_at_k(retrieved, relevant, k)
                retrieval_res[f"precision@{k}"] = p
                retrieval_res[f"recall@{k}"] = r
            retrieval_res["AP"] = average_precision_at_k(retrieved, relevant, max(topk_list))
            retrieval_res["RR"] = reciprocal_rank(retrieved, relevant)
            for k in topk_list:
                retrieval_res[f"nDCG@{k}"] = ndcg_at_k(retrieved, relevant_scores, k)
            
            retrieval_results.append(retrieval_res)
            for k in topk_list:
                accum[k]["precisions"].append(retrieval_res[f"precision@{k}"])
                accum[k]["recalls"].append(retrieval_res[f"recall@{k}"])
                accum[k]["ndcgs"].append(retrieval_res[f"nDCG@{k}"])
            aps.append(retrieval_res["AP"])
            rrs.append(retrieval_res["RR"])
            
            # 提取推荐结果用于诊断评估
            recommendation = rag_report.recommendation
            if isinstance(recommendation, dict):
                rec_t = recommendation.get("recommended_t_stage")
                rec_n = recommendation.get("recommended_n_stage")
                rec_m = recommendation.get("recommended_m_stage")
                
                # 从数据中获取真实的 TNM 分期作为 ground truth
                true_t = f"T{entry.get('t_stage', '')}"
                true_n = f"N{entry.get('n_stage', '')}"
                true_m = f"M{entry.get('m_stage', '')}"
                
                # 计算准确率
                t_is_correct = rec_t == true_t
                n_is_correct = rec_n == true_n
                m_is_correct = rec_m == true_m
                tnm_is_correct = t_is_correct and n_is_correct and m_is_correct
                
                if t_is_correct:
                    t_correct += 1
                if n_is_correct:
                    n_correct += 1
                if m_is_correct:
                    m_correct += 1
                if tnm_is_correct:
                    tnm_correct += 1
                total += 1
                
                diagnosis_res = {
                    "query_id": entry.get("query_id"),
                    "query_patient_id": query_patient_id,
                    "recommended_t": rec_t,
                    "recommended_n": rec_n,
                    "recommended_m": rec_m,
                    "true_t": true_t,
                    "true_n": true_n,
                    "true_m": true_m,
                    "t_correct": t_is_correct,
                    "n_correct": n_is_correct,
                    "m_correct": m_is_correct,
                    "tnm_correct": tnm_is_correct
                }
                diagnosis_results.append(diagnosis_res)
            
            print(f"Evaluated query {query_patient_id}")
            
        except Exception as e:
            print(f"Error evaluating query {query_patient_id}: {e}")
            continue
    
    # 构建检索评估摘要
    retrieval_summary = {
        "per_query": retrieval_results,
        "aggregates": {}
    }
    for k in topk_list:
        retrieval_summary["aggregates"][f"precision@{k}"] = statistics.mean(accum[k]["precisions"]) if accum[k]["precisions"] else 0.0
        retrieval_summary["aggregates"][f"recall@{k}"] = statistics.mean(accum[k]["recalls"]) if accum[k]["recalls"] else 0.0
        retrieval_summary["aggregates"][f"nDCG@{k}"] = statistics.mean(accum[k]["ndcgs"]) if accum[k]["ndcgs"] else 0.0
    retrieval_summary["aggregates"]["MAP"] = statistics.mean(aps) if aps else 0.0
    retrieval_summary["aggregates"]["MRR"] = statistics.mean(rrs) if rrs else 0.0
    
    # 构建诊断评估摘要
    diagnosis_summary = {
        "per_query": diagnosis_results,
        "aggregates": {
            "t_accuracy": t_correct / total if total > 0 else 0.0,
            "n_accuracy": n_correct / total if total > 0 else 0.0,
            "m_accuracy": m_correct / total if total > 0 else 0.0,
            "tnm_accuracy": tnm_correct / total if total > 0 else 0.0,
            "total_queries": total
        }
    }
    
    return {
        "retrieval": retrieval_summary,
        "diagnosis": diagnosis_summary
    }


def evaluate_llm_diagnosis_by_config(
    entries: List[dict],
    *,
    config_name: str,
    max_queries: int = 25,
) -> dict:
    """Evaluate LLM staging accuracy under a specific retrieval configuration.

    This calls `RAGReasoningEngine.retrieve_and_reason()` and compares the
    recommended TNM against ground truth from `retrieval_eval.jsonl`.
    """
    if RAGReasoningEngine is None:
        return {"error": "RAGReasoningEngine not available"}

    engine = RAGReasoningEngine()
    vector_db = PatientVectorDB()

    t_correct = n_correct = m_correct = tnm_correct = 0
    total = 0
    per_query = []

    # Evaluate how good the LLM-selected (final) similar cases are as a ranked list.
    selected_retrieval_per_query = []

    limited_entries = entries[:max_queries]
    for entry in limited_entries:
        query_patient_id = str(entry.get("query_patient_id"))
        query_patient_raw = entry.get("query_patient", {}) or {}
        query_patient = vector_db._convert_json_patient(query_patient_raw)
        query_patient["patient_id"] = query_patient_id

        true_t = f"T{entry.get('t_stage', '')}"
        true_n = f"N{entry.get('n_stage', '')}"
        true_m = f"M{entry.get('m_stage', '')}"
        if true_t == "T" or true_n == "N" or true_m == "M":
            continue

        relevant = set(entry.get("relevant_ids", []))
        relevant_scores = entry.get("relevance_scores", {})

        kwargs = {}
        if config_name == "baseline":
            kwargs = {"use_bm25": False, "use_cross_encoder": False}
        elif config_name == "current":
            kwargs = {"use_bm25": True, "use_cross_encoder": False}
        elif config_name == "proposed":
            kwargs = {"use_bm25": True, "use_cross_encoder": True}
        else:
            return {"error": f"unknown config_name={config_name}"}

        try:
            rag_report = engine.retrieve_and_reason(
                query_patient=query_patient,
                k=5,
                diversity_alpha=float(os.getenv("RAG_DIVERSITY_ALPHA", "0.3")),
                candidate_k=int(os.getenv("RAG_CANDIDATE_K", "100")),
                **kwargs,
            )
        except Exception as e:
            per_query.append(
                {
                    "query_patient_id": query_patient_id,
                    "error": str(e),
                }
            )
            selected_retrieval_per_query.append(
                {
                    "query_patient_id": query_patient_id,
                    "error": str(e),
                }
            )
            continue

        rec = rag_report.recommendation if isinstance(rag_report.recommendation, dict) else {}
        rec_t = rec.get("recommended_t_stage")
        rec_n = rec.get("recommended_n_stage")
        rec_m = rec.get("recommended_m_stage")

        t_is = rec_t == true_t
        n_is = rec_n == true_n
        m_is = rec_m == true_m
        tnm_is = t_is and n_is and m_is

        t_correct += int(t_is)
        n_correct += int(n_is)
        m_correct += int(m_is)
        tnm_correct += int(tnm_is)
        total += 1

        per_query.append(
            {
                "query_patient_id": query_patient_id,
                "recommended_t": rec_t,
                "recommended_n": rec_n,
                "recommended_m": rec_m,
                "true_t": true_t,
                "true_n": true_n,
                "true_m": true_m,
                "t_correct": t_is,
                "n_correct": n_is,
                "m_correct": m_is,
                "tnm_correct": tnm_is,
                "confidence": getattr(rag_report, "confidence", None),
            }
        )

        # Retrieval-quality evaluation for the LLM-selected similar cases list
        selected_ids = [str(c.get("patient_id")) for c in (rag_report.similar_cases or []) if c.get("patient_id") is not None]
        selected_entry = {
            "query_id": entry.get("query_id"),
            "query_patient_id": query_patient_id,
            "retrieved_ids": selected_ids,
            "relevant_ids": list(relevant),
            "relevance_scores": relevant_scores,
        }
        # LLM-selected list is typically size 5; evaluate at k<=5 to avoid misleading precision@10.
        selected_retrieval_per_query.append(evaluate_query(selected_entry, topk_list=(1, 3, 5)))

    def _aggregate_retrieval(per_query_list: List[dict], topk_list=(1, 3, 5)) -> dict:
        summary = {"per_query": per_query_list, "aggregates": {}}
        if not per_query_list:
            return summary
        # Only aggregate entries that actually have metrics (skip error-only rows)
        metric_rows = [r for r in per_query_list if isinstance(r, dict) and any(k.startswith("precision@") for k in r.keys())]
        if not metric_rows:
            return summary
        for k in topk_list:
            summary["aggregates"][f"precision@{k}"] = statistics.mean([x[f"precision@{k}"] for x in metric_rows])
            summary["aggregates"][f"recall@{k}"] = statistics.mean([x[f"recall@{k}"] for x in metric_rows])
            summary["aggregates"][f"nDCG@{k}"] = statistics.mean([x[f"nDCG@{k}"] for x in metric_rows])
        summary["aggregates"]["MAP"] = statistics.mean([x["AP"] for x in metric_rows])
        summary["aggregates"]["MRR"] = statistics.mean([x["RR"] for x in metric_rows])
        summary["aggregates"]["total_queries"] = len(metric_rows)
        return summary

    return {
        "config": config_name,
        "per_query": per_query,
        "llm_selected_cases_retrieval": _aggregate_retrieval(selected_retrieval_per_query),
        "aggregates": {
            "t_accuracy": (t_correct / total) if total else 0.0,
            "n_accuracy": (n_correct / total) if total else 0.0,
            "m_accuracy": (m_correct / total) if total else 0.0,
            "tnm_accuracy": (tnm_correct / total) if total else 0.0,
            "total_queries": total,
        },
    }


def write_to_jsonl(data: dict, file_path: Path) -> None:
    """将数据写入 JSONL 文件"""
    with file_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")
    print(f"Data written to {file_path}")


def _compute_retrieved_ids_for_configs(
    *,
    engine: "RAGReasoningEngine",
    vector_db: PatientVectorDB,
    query_patient_raw: dict,
    query_patient_id: str,
    topk: int,
    candidate_k: int,
    diversity_alpha: float,
    use_structured_tokens: bool,
    stage_diversity_beta: float,
) -> Dict[str, List[str]]:
    """Return retrieved ids for baseline/current/proposed without calling LLM."""
    query_patient = vector_db._convert_json_patient(query_patient_raw)
    query_patient["patient_id"] = query_patient_id

    query_vector = vector_db.vectorize_query(query_patient)

    # baseline: vector-only topk
    baseline = vector_db.search(
        query_vector,
        k=topk,
        exclude_patient_id=query_patient_id,
        search_k=max(candidate_k, topk),
    )

    # current/proposed: vector candidates -> BM25 -> (optional CE) -> MMR -> topk
    candidates = vector_db.search(
        query_vector,
        k=candidate_k,
        exclude_patient_id=query_patient_id,
        search_k=candidate_k,
    )

    current_ranked = engine._rerank_with_bm25(
        query_patient,
        candidates,
        vector_weight=0.7,
        bm25_weight=0.3,
        use_structured_tokens=use_structured_tokens,
    )
    current_diverse = engine._ensure_diversity(
        current_ranked,
        query_vector,
        k=topk,
        alpha=diversity_alpha,
        stage_diversity_beta=stage_diversity_beta,
    )

    proposed_ranked = engine._rerank_with_bm25(
        query_patient,
        candidates,
        vector_weight=0.7,
        bm25_weight=0.3,
        use_structured_tokens=use_structured_tokens,
    )
    proposed_ranked = engine._rerank_with_cross_encoder(
        query_patient=query_patient,
        candidates=proposed_ranked,
        rerank_top_n=min(50, len(proposed_ranked)),
        rerank_weight=0.6,
        use_structured_tokens=use_structured_tokens,
    )
    proposed_diverse = engine._ensure_diversity(
        proposed_ranked,
        query_vector,
        k=topk,
        alpha=diversity_alpha,
        stage_diversity_beta=stage_diversity_beta,
    )

    return {
        "baseline": [str(x.get("patient_id")) for x in baseline],
        "current": [str(x.get("patient_id")) for x in current_diverse],
        "proposed": [str(x.get("patient_id")) for x in proposed_diverse],
    }


def evaluate_retrieval_configs(
    entries: List[dict],
    *,
    topk_list=(1, 3, 5, 10),
    candidate_k: int = 100,
    diversity_alpha: float = 0.3,
    use_structured_tokens: bool = True,
    stage_diversity_beta: float = 0.0,
) -> dict:
    """Evaluate baseline/current/proposed retrieval configs on the same labeled dataset."""
    if RAGReasoningEngine is None:
        return {"error": "RAGReasoningEngine not available"}

    engine = RAGReasoningEngine()
    vector_db = PatientVectorDB()

    topk = max(topk_list)
    per_query: Dict[str, List[dict]] = {"baseline": [], "current": [], "proposed": []}

    for entry in entries:
        query_patient_id = str(entry.get("query_patient_id"))
        query_patient_raw = entry.get("query_patient", {}) or {}
        relevant = set(entry.get("relevant_ids", []))
        relevant_scores = entry.get("relevance_scores", {})

        retrieved_by_cfg = _compute_retrieved_ids_for_configs(
            engine=engine,
            vector_db=vector_db,
            query_patient_raw=query_patient_raw,
            query_patient_id=query_patient_id,
            topk=topk,
            candidate_k=candidate_k,
            diversity_alpha=diversity_alpha,
            use_structured_tokens=use_structured_tokens,
            stage_diversity_beta=stage_diversity_beta,
        )

        for cfg in ("baseline", "current", "proposed"):
            entry_for_eval = {
                "query_id": entry.get("query_id"),
                "query_patient_id": query_patient_id,
                "retrieved_ids": retrieved_by_cfg[cfg],
                "relevant_ids": list(relevant),
                "relevance_scores": relevant_scores,
            }
            per_query[cfg].append(evaluate_query(entry_for_eval, topk_list))

    def _aggregate(per_query_list: List[dict]) -> dict:
        summary = {"per_query": per_query_list, "aggregates": {}}
        for k in topk_list:
            summary["aggregates"][f"precision@{k}"] = statistics.mean([x[f"precision@{k}"] for x in per_query_list]) if per_query_list else 0.0
            summary["aggregates"][f"recall@{k}"] = statistics.mean([x[f"recall@{k}"] for x in per_query_list]) if per_query_list else 0.0
            summary["aggregates"][f"nDCG@{k}"] = statistics.mean([x[f"nDCG@{k}"] for x in per_query_list]) if per_query_list else 0.0
        summary["aggregates"]["MAP"] = statistics.mean([x["AP"] for x in per_query_list]) if per_query_list else 0.0
        summary["aggregates"]["MRR"] = statistics.mean([x["RR"] for x in per_query_list]) if per_query_list else 0.0
        return summary

    return {
        "baseline": _aggregate(per_query["baseline"]),
        "current": _aggregate(per_query["current"]),
        "proposed": _aggregate(per_query["proposed"]),
        "settings": {
            "candidate_k": candidate_k,
            "diversity_alpha": diversity_alpha,
            "use_structured_tokens": use_structured_tokens,
            "stage_diversity_beta": stage_diversity_beta,
        },
    }


def main():
    root = Path(".")
    data_path = root / "data" / "retrieval_eval.jsonl"
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not data_path.exists():
        print("No evaluation data found at", data_path)
        return
    entries = load_jsonl(data_path)
    
    print("Evaluating dataset-provided retrieval (retrieved_ids in jsonl)...")
    dataset_summary = evaluate_all(entries)

    # baseline/current/proposed comparison (no LLM calls)
    candidate_k = int(os.getenv("RAG_CANDIDATE_K", "100"))
    diversity_alpha = float(os.getenv("RAG_DIVERSITY_ALPHA", "0.3"))
    use_structured_tokens = os.getenv("RAG_USE_STRUCTURED_TOKENS", "true").strip().lower() in ("1", "true", "yes", "y", "on")
    stage_diversity_beta = float(os.getenv("RAG_STAGE_DIVERSITY_BETA", "0.0"))

    print("Evaluating retrieval configs (baseline/current/proposed) ...")
    cfg_summary = evaluate_retrieval_configs(
        entries,
        topk_list=(1, 3, 5, 10),
        candidate_k=candidate_k,
        diversity_alpha=diversity_alpha,
        use_structured_tokens=use_structured_tokens,
        stage_diversity_beta=stage_diversity_beta,
    )

    all_results = {
        "dataset_retrieval": dataset_summary,
        "baseline": cfg_summary.get("baseline", {}),
        "current": cfg_summary.get("current", {}),
        "proposed": cfg_summary.get("proposed", {}),
        "settings": cfg_summary.get("settings", {}),
        # Backward-compatible keys: treat "current" as main result
        "per_query": cfg_summary.get("current", {}).get("per_query", []),
        "aggregates": cfg_summary.get("current", {}).get("aggregates", {}),
    }

    # # Optional: run LLM diagnosis accuracy evaluation
    # run_diag = os.getenv("EVAL_RUN_LLM_DIAG", "false").strip().lower() in ("1", "true", "yes", "y", "on")
    # if run_diag:
    #     max_queries = int(os.getenv("EVAL_MAX_QUERIES", "25"))
    #     configs = [s.strip() for s in os.getenv("EVAL_DIAG_CONFIGS", "current,proposed").split(",") if s.strip()]
    #     diag = {}
    #     for cfg in configs:
    #         print(f"Evaluating LLM diagnosis accuracy for config={cfg} (max_queries={max_queries}) ...")
    #         diag[cfg] = evaluate_llm_diagnosis_by_config(entries, config_name=cfg, max_queries=max_queries)
    #     all_results["llm_diagnosis"] = diag
    # 运行 evaluate_retrieval_and_diagnosis
    # all_results = {}
    # print("Evaluating retrieval and diagnosis together...")
    # retrieval_diagnosis_results = evaluate_retrieval_and_diagnosis(entries)
    # all_results["retrieval_and_diagnosis"] = retrieval_diagnosis_results
    
    # 写入结果文件
    out_file = out_dir / "evaluation_results.json"
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print("Saved evaluation results to", out_file)
    
    def _print_cfg(name: str):
        block = all_results.get(name, {})
        agg = block.get("aggregates", {}) if isinstance(block, dict) else {}
        if not agg:
            print(f"\n{name} Retrieval Results: (missing)")
            return
        lines = [f"{k}: {v:.4f}" for k, v in agg.items()]
        print(f"\n{name} Retrieval Results:")
        print(" | ".join(lines))

    _print_cfg("dataset_retrieval")
    _print_cfg("baseline")
    _print_cfg("current")
    _print_cfg("proposed")

    if "llm_diagnosis" in all_results:
        print("\nLLM diagnosis accuracy (by config):")
        for cfg, block in (all_results.get("llm_diagnosis") or {}).items():
            agg = (block or {}).get("aggregates", {})
            if not agg:
                print(f"- {cfg}: (missing)")
                continue
            print(
                f"- {cfg}: t={agg.get('t_accuracy', 0.0):.4f} n={agg.get('n_accuracy', 0.0):.4f} "
                f"m={agg.get('m_accuracy', 0.0):.4f} tnm={agg.get('tnm_accuracy', 0.0):.4f} "
                f"(n={agg.get('total_queries', 0)})"
            )

        print("\nLLM selected similar-cases retrieval quality (by config):")
        for cfg, block in (all_results.get("llm_diagnosis") or {}).items():
            sel = (block or {}).get("llm_selected_cases_retrieval", {})
            agg = (sel or {}).get("aggregates", {})
            if not agg:
                print(f"- {cfg}: (missing)")
                continue
            keys = ["precision@1", "precision@3", "precision@5", "MAP", "MRR"]
            line = " | ".join([f"{k}: {agg.get(k, 0.0):.4f}" for k in keys])
            print(f"- {cfg}: {line} (n={agg.get('total_queries', 0)})")
    # if "retrieval_and_diagnosis" in all_results:
    #     print("\nRetrieval and Diagnosis Evaluation:")
    #     retrieval_results = all_results["retrieval_and_diagnosis"].get("retrieval", {})
    #     diagnosis_results = all_results["retrieval_and_diagnosis"].get("diagnosis", {})
        
    #     print("\nRetrieval Results:")
    #     retrieval_agg = retrieval_results.get("aggregates", {})
    #     if retrieval_agg:
    #         lines = [f"{k}: {v:.4f}" for k, v in retrieval_agg.items()]
    #         print(" | ".join(lines))
        
    #     print("\nDiagnosis Results:")
    #     diagnosis_agg = diagnosis_results.get("aggregates", {})
    #     if diagnosis_agg:
    #         print(f"t_accuracy: {diagnosis_agg.get('t_accuracy', 0.0):.4f}")
    #         print(f"n_accuracy: {diagnosis_agg.get('n_accuracy', 0.0):.4f}")
    #         print(f"m_accuracy: {diagnosis_agg.get('m_accuracy', 0.0):.4f}")
    #         print(f"tnm_accuracy: {diagnosis_agg.get('tnm_accuracy', 0.0):.4f}")
    #         print(f"total_queries: {diagnosis_agg.get('total_queries', 0)}")
    


if __name__ == "__main__":
    main()
