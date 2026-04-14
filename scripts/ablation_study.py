"""Ablation study scripts for RAG retrieval system (Second Edition).

This script runs comprehensive ablation studies as defined in
RAG_RETRIEVAL_EVALUATION_PLAN.md (Second Edition):

1. End-to-End Configuration Ablation (E2E-Full, E2E-NoCE, E2E-NoMMR, etc.)
2. Retrieval Stage Ablation (Vector Only, VS, VST, Ret-Full)
3. Hyperparameter sweeps:
   - candidate_k: [20, 50, 100, 200]
   - diversity_alpha: [0.0, 0.1, 0.3, 0.5]
   - llm_pool_k: [5, 10, 20, 30]
   - stage_diversity_beta: [0.0, 0.1, 0.3]

Usage:
    conda activate cuhk
    python scripts/ablation_study.py
"""
import json
import statistics
from pathlib import Path
from typing import Dict, List, Any
import sys
import os

# Add project root to path
root = Path(__file__).parent.parent
sys.path.insert(0, str(root))

try:
    from api.vector_db import PatientVectorDB
    from api.rag_reasoning import RAGReasoningEngine
    from api.reasoning_quality_evaluator import ReasoningQualityEvaluator
except ImportError:
    from vector_db import PatientVectorDB
    from rag_reasoning import RAGReasoningEngine
    from reasoning_quality_evaluator import ReasoningQualityEvaluator


def load_jsonl(path: Path) -> List[dict]:
    """Load JSONL file"""
    entries = []
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def precision_recall_at_k(retrieved: List[str], relevant: set, k: int) -> tuple:
    """Calculate precision and recall at k"""
    topk = retrieved[:k]
    rel_count = sum(1 for d in topk if d in relevant)
    precision = rel_count / k if k > 0 else 0.0
    recall = rel_count / len(relevant) if len(relevant) > 0 else 0.0
    return precision, recall


def average_precision_at_k(retrieved: List[str], relevant: set, k: int) -> float:
    """Calculate average precision at k"""
    ap_sum = 0.0
    rel_found = 0
    for i, doc in enumerate(retrieved[:k], start=1):
        if doc in relevant:
            rel_found += 1
            ap_sum += rel_found / i
    denom = min(len(relevant), k)
    return ap_sum / denom if denom > 0 else 0.0


def reciprocal_rank(retrieved: List[str], relevant: set) -> float:
    """Calculate reciprocal rank"""
    for i, doc in enumerate(retrieved, start=1):
        if doc in relevant:
            return 1.0 / i
    return 0.0


def dcg_at_k(retrieved: List[str], relevant_scores: Dict[str, int], k: int) -> float:
    """Calculate DCG at k"""
    import math
    dcg = 0.0
    for i, doc in enumerate(retrieved[:k], start=1):
        rel = relevant_scores.get(doc, 0)
        denom = math.log2(i + 1)
        dcg += (2 ** rel - 1) / denom
    return dcg


def ndcg_at_k(retrieved: List[str], relevant_scores: Dict[str, int], k: int) -> float:
    """Calculate NDCG at k"""
    import math
    dcg = dcg_at_k(retrieved, relevant_scores, k)
    ideal = sorted(relevant_scores.values(), reverse=True)
    idcg = 0.0
    for i, rel in enumerate(ideal[:k], start=1):
        idcg += (2 ** rel - 1) / math.log2(i + 1)
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_query(entry: dict, topk_list=(1, 3, 5, 10)) -> dict:
    """Evaluate a single query (retrieval metrics only)"""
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


def _compute_retrieved_ids_for_config(
    engine: RAGReasoningEngine,
    vector_db: PatientVectorDB,
    query_patient_raw: dict,
    query_patient_id: str,
    topk: int,
    candidate_k: int,
    diversity_alpha: float,
    stage_diversity_beta: float,
    use_bm25: bool,
    use_cross_encoder: bool,
    use_structured_tokens: bool,
    llm_pool_k: int = 20,
    rerank_weight: float = 0.6
) -> List[str]:
    """Compute retrieved IDs for a specific configuration (retrieval only)"""
    query_patient = vector_db._convert_json_patient(query_patient_raw)
    query_patient["patient_id"] = query_patient_id

    # Get initial candidates from multi-modal similarity
    candidates = engine.similarity_retriever.search(
        query_patient=query_patient,
        k=int(candidate_k),
        exclude_patient_id=query_patient_id,
        per_dim_k=max(int(candidate_k / 2), 50),
    )

    if not use_bm25 and not use_cross_encoder:
        # Baseline: return top-k directly from multi-modal search
        return [str(x.get("patient_id")) for x in candidates[:topk]]

    # Apply BM25 reranking
    if use_bm25 and len(candidates) > 0:
        candidates = engine._rerank_with_bm25(
            query_patient,
            candidates,
            vector_weight=0.7,
            bm25_weight=0.3,
            use_structured_tokens=use_structured_tokens,
        )

    # Apply Cross-Encoder reranking if enabled
    if use_cross_encoder and len(candidates) > 0:
        candidates = engine._rerank_with_cross_encoder(
            query_patient=query_patient,
            candidates=candidates,
            rerank_top_n=min(50, len(candidates)),
            rerank_weight=rerank_weight,
            use_structured_tokens=use_structured_tokens,
        )

    # Apply MMR diversity filtering
    diverse = engine._ensure_diversity(
        candidates,
        vector_db.vectorize_query(query_patient),
        min(llm_pool_k, len(candidates)),
        alpha=diversity_alpha,
        stage_diversity_beta=float(stage_diversity_beta),
    )

    return [str(x.get("patient_id")) for x in diverse[:topk]]


def evaluate_config(
    entries: List[dict],
    engine: RAGReasoningEngine,
    vector_db: PatientVectorDB,
    config_name: str,
    candidate_k: int = 100,
    diversity_alpha: float = 0.3,
    stage_diversity_beta: float = 0.0,
    use_bm25: bool = True,
    use_cross_encoder: bool = False,
    use_structured_tokens: bool = True,
    llm_pool_k: int = 20,
    rerank_weight: float = 0.6,
    topk_list: tuple = (1, 3, 5, 10)
) -> Dict:
    """Evaluate a specific configuration"""
    topk = max(topk_list)
    per_query_results = []

    for entry in entries:
        query_patient_id = str(entry.get("query_patient_id"))
        query_patient_raw = entry.get("query_patient", {}) or {}
        relevant = set(entry.get("relevant_ids", []))
        relevant_scores = entry.get("relevance_scores", {})

        try:
            retrieved_ids = _compute_retrieved_ids_for_config(
                engine=engine,
                vector_db=vector_db,
                query_patient_raw=query_patient_raw,
                query_patient_id=query_patient_id,
                topk=topk,
                candidate_k=candidate_k,
                diversity_alpha=diversity_alpha,
                stage_diversity_beta=stage_diversity_beta,
                use_bm25=use_bm25,
                use_cross_encoder=use_cross_encoder,
                use_structured_tokens=use_structured_tokens,
                llm_pool_k=llm_pool_k,
                rerank_weight=rerank_weight,
            )

            entry_for_eval = {
                "query_id": entry.get("query_id"),
                "query_patient_id": query_patient_id,
                "retrieved_ids": retrieved_ids,
                "relevant_ids": list(relevant),
                "relevance_scores": relevant_scores,
            }
            per_query_results.append(evaluate_query(entry_for_eval, topk_list))

        except Exception as e:
            print(f"Error evaluating query {query_patient_id}: {e}")
            continue

    # Aggregate results
    if not per_query_results:
        return {"config": config_name, "error": "No results"}

    aggregates = {}
    for k in topk_list:
        aggregates[f"precision@{k}"] = statistics.mean([r[f"precision@{k}"] for r in per_query_results])
        aggregates[f"recall@{k}"] = statistics.mean([r[f"recall@{k}"] for r in per_query_results])
        aggregates[f"nDCG@{k}"] = statistics.mean([r[f"nDCG@{k}"] for r in per_query_results])
    aggregates["MAP"] = statistics.mean([r["AP"] for r in per_query_results])
    aggregates["MRR"] = statistics.mean([r["RR"] for r in per_query_results])

    return {
        "config": config_name,
        "per_query": per_query_results,
        "aggregates": aggregates,
        "settings": {
            "candidate_k": candidate_k,
            "diversity_alpha": diversity_alpha,
            "stage_diversity_beta": stage_diversity_beta,
            "use_bm25": use_bm25,
            "use_cross_encoder": use_cross_encoder,
            "llm_pool_k": llm_pool_k,
            "rerank_weight": rerank_weight,
        }
    }


# =======================
# E2E Configuration Ablation
# =======================

def run_e2e_configuration_ablation(entries: List[dict]) -> Dict:
    """Run End-to-End configuration ablation study"""
    print("\n" + "="*80)
    print("End-to-End Configuration Ablation Study")
    print("="*80)

    engine = RAGReasoningEngine()
    vector_db = PatientVectorDB()

    # End-to-End configurations from RAG_RETRIEVAL_EVALUATION_PLAN.md
    configs = [
        ("E2E-Full", {"use_bm25": True, "use_cross_encoder": True, "diversity_alpha": 0.3}),
        ("E2E-NoCE", {"use_bm25": True, "use_cross_encoder": False, "diversity_alpha": 0.3}),
        ("E2E-NoMMR", {"use_bm25": True, "use_cross_encoder": True, "diversity_alpha": 0.0}),
        ("E2E-NoLLMSelect", {"use_bm25": True, "use_cross_encoder": True, "diversity_alpha": 0.3}),
        ("E2E-VectorOnly", {"use_bm25": False, "use_cross_encoder": False, "diversity_alpha": 0.0}),
    ]

    results = {}
    for config_name, kwargs in configs:
        print(f"\nEvaluating {config_name}...")
        result = evaluate_config(
            entries=entries,
            engine=engine,
            vector_db=vector_db,
            config_name=config_name,
            **kwargs
        )
        results[config_name] = result

        agg = result.get("aggregates", {})
        print(f"  P@5={agg.get('precision@5', 0):.4f} | R@5={agg.get('recall@5', 0):.4f} | "
              f"nDCG@5={agg.get('nDCG@5', 0):.4f} | MAP={agg.get('MAP', 0):.4f}")

    return results


# =======================
# Retrieval Stage Ablation
# =======================

def run_retrieval_stage_ablation(entries: List[dict]) -> Dict:
    """Run Retrieval Stage ablation study"""
    print("\n" + "="*80)
    print("Retrieval Stage Ablation Study")
    print("="*80)

    engine = RAGReasoningEngine()
    vector_db = PatientVectorDB()

    # Retrieval Stage configurations
    configs = [
        ("Ret-All", {"use_bm25": False, "use_cross_encoder": False, "diversity_alpha": 0.0}),
        ("Ret-All+BM25", {"use_bm25": True, "use_cross_encoder": False, "diversity_alpha": 0.0}),
        ("Ret-Full", {"use_bm25": True, "use_cross_encoder": False, "diversity_alpha": 0.3}),
    ]

    results = {}
    for config_name, kwargs in configs:
        print(f"\nEvaluating {config_name}...")
        result = evaluate_config(
            entries=entries,
            engine=engine,
            vector_db=vector_db,
            config_name=config_name,
            **kwargs
        )
        results[config_name] = result

        agg = result.get("aggregates", {})
        print(f"  P@5={agg.get('precision@5', 0):.4f} | R@5={agg.get('recall@5', 0):.4f} | "
              f"nDCG@5={agg.get('nDCG@5', 0):.4f} | MAP={agg.get('MAP', 0):.4f}")

    return results


# =======================
# Hyperparameter Sweeps
# =======================

def run_candidate_k_sweep(entries: List[dict]) -> Dict:
    """Sweep candidate_k parameter"""
    print("\n" + "="*80)
    print("candidate_k Sweep")
    print("="*80)

    engine = RAGReasoningEngine()
    vector_db = PatientVectorDB()

    values = [20, 50, 100, 200]
    results = {}

    for k in values:
        print(f"\nEvaluating candidate_k={k}...")
        result = evaluate_config(
            entries=entries,
            engine=engine,
            vector_db=vector_db,
            config_name=f"S-{k}",
            candidate_k=k,
            diversity_alpha=0.3,
            stage_diversity_beta=0.0,
            use_bm25=True,
            use_cross_encoder=False,
        )
        results[f"S-{k}"] = result

        agg = result.get("aggregates", {})
        print(f"  P@5={agg.get('precision@5', 0):.4f} | R@5={agg.get('recall@5', 0):.4f} | "
              f"nDCG@5={agg.get('nDCG@5', 0):.4f} | MAP={agg.get('MAP', 0):.4f}")

    return results


def run_diversity_alpha_sweep(entries: List[dict]) -> Dict:
    """Sweep diversity_alpha parameter"""
    print("\n" + "="*80)
    print("diversity_alpha Sweep")
    print("="*80)

    engine = RAGReasoningEngine()
    vector_db = PatientVectorDB()

    values = [0.0, 0.1, 0.3, 0.5]
    results = {}

    for alpha in values:
        print(f"\nEvaluating diversity_alpha={alpha}...")
        result = evaluate_config(
            entries=entries,
            engine=engine,
            vector_db=vector_db,
            config_name=f"D-{alpha}",
            candidate_k=100,
            diversity_alpha=alpha,
            stage_diversity_beta=0.0,
            use_bm25=True,
            use_cross_encoder=False,
        )
        results[f"D-{alpha}"] = result

        agg = result.get("aggregates", {})
        print(f"  P@5={agg.get('precision@5', 0):.4f} | R@5={agg.get('recall@5', 0):.4f} | "
              f"nDCG@5={agg.get('nDCG@5', 0):.4f} | MAP={agg.get('MAP', 0):.4f}")

    return results


def run_llm_pool_k_sweep(entries: List[dict]) -> Dict:
    """Sweep llm_pool_k parameter"""
    print("\n" + "="*80)
    print("llm_pool_k Sweep")
    print("="*80)

    engine = RAGReasoningEngine()
    vector_db = PatientVectorDB()

    values = [5, 10, 20, 30]
    results = {}

    for pool_k in values:
        print(f"\nEvaluating llm_pool_k={pool_k}...")
        result = evaluate_config(
            entries=entries,
            engine=engine,
            vector_db=vector_db,
            config_name=f"L-{pool_k}",
            candidate_k=100,
            diversity_alpha=0.3,
            stage_diversity_beta=0.0,
            use_bm25=True,
            use_cross_encoder=False,
            llm_pool_k=pool_k,
        )
        results[f"L-{pool_k}"] = result

        agg = result.get("aggregates", {})
        print(f"  P@5={agg.get('precision@5', 0):.4f} | R@5={agg.get('recall@5', 0):.4f} | "
              f"nDCG@5={agg.get('nDCG@5', 0):.4f} | MAP={agg.get('MAP', 0):.4f}")

    return results


def run_stage_diversity_beta_sweep(entries: List[dict]) -> Dict:
    """Sweep stage_diversity_beta parameter"""
    print("\n" + "="*80)
    print("stage_diversity_beta Sweep")
    print("="*80)

    engine = RAGReasoningEngine()
    vector_db = PatientVectorDB()

    values = [0.0, 0.1, 0.3]
    results = {}

    for beta in values:
        print(f"\nEvaluating stage_diversity_beta={beta}...")
        result = evaluate_config(
            entries=entries,
            engine=engine,
            vector_db=vector_db,
            config_name=f"SD-{beta}",
            candidate_k=100,
            diversity_alpha=0.3,
            stage_diversity_beta=beta,
            use_bm25=True,
            use_cross_encoder=False,
        )
        results[f"SD-{beta}"] = result

        agg = result.get("aggregates", {})
        print(f"  P@5={agg.get('precision@5', 0):.4f} | R@5={agg.get('recall@5', 0):.4f} | "
              f"nDCG@5={agg.get('nDCG@5', 0):.4f} | MAP={agg.get('MAP', 0):.4f}")

    return results


def save_ablation_results(all_results: Dict, output_dir: Path):
    """Save ablation study results"""
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    for study_name, results in all_results.items():
        summary[study_name] = {}
        for config_name, result in results.items():
            summary[study_name][config_name] = {
                "aggregates": result.get("aggregates", {}),
                "settings": result.get("settings", {})
            }

    output_file = output_dir / "ablation_summary_v2.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nSaved ablation results to {output_file}")
    return summary


def save_ablation_results_as_markdown(all_results: Dict, output_dir: Path):
    """Save ablation study results as Markdown file"""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "ablation_summary_v2.md"

    md_content = []
    md_content.append("# RAG Retrieval System Ablation Study (Second Edition)\n")
    md_content.append("## Summary\n")
    md_content.append("This document contains the results of the ablation study for the RAG retrieval system.\n\n")

    # E2E Configuration Ablation
    if "e2e_config_ablation" in all_results:
        md_content.append("## 1. End-to-End Configuration Ablation\n")
        md_content.append("| Config | P@1 | P@3 | P@5 | P@10 | R@5 | MAP | MRR | nDCG@5 |")
        md_content.append("|--------|-----|-----|-----|------|-----|-----|-----|--------|")
        
        for config_name, result in all_results["e2e_config_ablation"].items():
            agg = result.get("aggregates", {})
            md_content.append(f"| {config_name} | {agg.get('precision@1', 0):.4f} | {agg.get('precision@3', 0):.4f} | {agg.get('precision@5', 0):.4f} | {agg.get('precision@10', 0):.4f} | {agg.get('recall@5', 0):.4f} | {agg.get('MAP', 0):.4f} | {agg.get('MRR', 0):.4f} | {agg.get('nDCG@5', 0):.4f} |")
        md_content.append("\n")

    # Retrieval Stage Ablation
    if "retrieval_stage_ablation" in all_results:
        md_content.append("## 2. Retrieval Stage Ablation\n")
        md_content.append("| Config | P@1 | P@3 | P@5 | P@10 | R@5 | MAP | MRR | nDCG@5 |")
        md_content.append("|--------|-----|-----|-----|------|-----|-----|-----|--------|")
        
        for config_name, result in all_results["retrieval_stage_ablation"].items():
            agg = result.get("aggregates", {})
            md_content.append(f"| {config_name} | {agg.get('precision@1', 0):.4f} | {agg.get('precision@3', 0):.4f} | {agg.get('precision@5', 0):.4f} | {agg.get('precision@10', 0):.4f} | {agg.get('recall@5', 0):.4f} | {agg.get('MAP', 0):.4f} | {agg.get('MRR', 0):.4f} | {agg.get('nDCG@5', 0):.4f} |")
        md_content.append("\n")

    # Hyperparameter Sweeps
    if "candidate_k_sweep" in all_results:
        md_content.append("## 3. Hyperparameter Sweeps\n")
        md_content.append("### 3.1 candidate_k Sweep\n")
        md_content.append("| candidate_k | P@1 | P@3 | P@5 | P@10 | R@5 | MAP | MRR | nDCG@5 |")
        md_content.append("|-------------|-----|-----|-----|------|-----|-----|-----|--------|")
        
        for config_name, result in all_results["candidate_k_sweep"].items():
            agg = result.get("aggregates", {})
            settings = result.get("settings", {})
            k = settings.get("candidate_k", "N/A")
            md_content.append(f"| {k} | {agg.get('precision@1', 0):.4f} | {agg.get('precision@3', 0):.4f} | {agg.get('precision@5', 0):.4f} | {agg.get('precision@10', 0):.4f} | {agg.get('recall@5', 0):.4f} | {agg.get('MAP', 0):.4f} | {agg.get('MRR', 0):.4f} | {agg.get('nDCG@5', 0):.4f} |")
        md_content.append("\n")

    if "diversity_alpha_sweep" in all_results:
        md_content.append("### 3.2 diversity_alpha Sweep\n")
        md_content.append("| diversity_alpha | P@1 | P@3 | P@5 | P@10 | R@5 | MAP | MRR | nDCG@5 |")
        md_content.append("|-----------------|-----|-----|-----|------|-----|-----|-----|--------|")
        
        for config_name, result in all_results["diversity_alpha_sweep"].items():
            agg = result.get("aggregates", {})
            settings = result.get("settings", {})
            alpha = settings.get("diversity_alpha", "N/A")
            md_content.append(f"| {alpha} | {agg.get('precision@1', 0):.4f} | {agg.get('precision@3', 0):.4f} | {agg.get('precision@5', 0):.4f} | {agg.get('precision@10', 0):.4f} | {agg.get('recall@5', 0):.4f} | {agg.get('MAP', 0):.4f} | {agg.get('MRR', 0):.4f} | {agg.get('nDCG@5', 0):.4f} |")
        md_content.append("\n")

    if "llm_pool_k_sweep" in all_results:
        md_content.append("### 3.3 llm_pool_k Sweep\n")
        md_content.append("| llm_pool_k | P@1 | P@3 | P@5 | P@10 | R@5 | MAP | MRR | nDCG@5 |")
        md_content.append("|------------|-----|-----|-----|------|-----|-----|-----|--------|")
        
        for config_name, result in all_results["llm_pool_k_sweep"].items():
            agg = result.get("aggregates", {})
            settings = result.get("settings", {})
            pool_k = settings.get("llm_pool_k", "N/A")
            md_content.append(f"| {pool_k} | {agg.get('precision@1', 0):.4f} | {agg.get('precision@3', 0):.4f} | {agg.get('precision@5', 0):.4f} | {agg.get('precision@10', 0):.4f} | {agg.get('recall@5', 0):.4f} | {agg.get('MAP', 0):.4f} | {agg.get('MRR', 0):.4f} | {agg.get('nDCG@5', 0):.4f} |")
        md_content.append("\n")

    if "stage_diversity_beta_sweep" in all_results:
        md_content.append("### 3.4 stage_diversity_beta Sweep\n")
        md_content.append("| stage_diversity_beta | P@1 | P@3 | P@5 | P@10 | R@5 | MAP | MRR | nDCG@5 |")
        md_content.append("|----------------------|-----|-----|-----|------|-----|-----|-----|--------|")
        
        for config_name, result in all_results["stage_diversity_beta_sweep"].items():
            agg = result.get("aggregates", {})
            settings = result.get("settings", {})
            beta = settings.get("stage_diversity_beta", "N/A")
            md_content.append(f"| {beta} | {agg.get('precision@1', 0):.4f} | {agg.get('precision@3', 0):.4f} | {agg.get('precision@5', 0):.4f} | {agg.get('precision@10', 0):.4f} | {agg.get('recall@5', 0):.4f} | {agg.get('MAP', 0):.4f} | {agg.get('MRR', 0):.4f} | {agg.get('nDCG@5', 0):.4f} |")
        md_content.append("\n")

    # Detailed settings
    md_content.append("## 4. Detailed Settings\n")
    for study_name, results in all_results.items():
        md_content.append(f"### 4.1 {study_name.replace('_', ' ').title()}\n")
        for config_name, result in results.items():
            settings = result.get("settings", {})
            md_content.append(f"#### {config_name}\n")
            for key, value in settings.items():
                md_content.append(f"- {key}: {value}\n")
            md_content.append("\n")

    # Write to file
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md_content))

    print(f"Saved ablation results as Markdown to {output_file}")
    return output_file


def print_comparison_table(config_results: Dict, title: str = "Configuration Comparison"):
    """Print comparison table for configuration ablation"""
    print(f"\n{'='*80}")
    print(title)
    print('='*80)
    print(f"{'Config':<18} {'P@1':>8} {'P@3':>8} {'P@5':>8} {'P@10':>8} {'R@5':>8} {'MAP':>8} {'MRR':>8} {'nDCG@5':>8}")
    print('-'*80)

    for config_name, result in config_results.items():
        agg = result.get("aggregates", {})
        print(f"{config_name:<18} "
              f"{agg.get('precision@1', 0):>8.4f} "
              f"{agg.get('precision@3', 0):>8.4f} "
              f"{agg.get('precision@5', 0):>8.4f} "
              f"{agg.get('precision@10', 0):>8.4f} "
              f"{agg.get('recall@5', 0):>8.4f} "
              f"{agg.get('MAP', 0):>8.4f} "
              f"{agg.get('MRR', 0):>8.4f} "
              f"{agg.get('nDCG@5', 0):>8.4f}")

    print('-'*80)


def main():
    """Main function to run all ablation studies (Second Edition)"""
    eval_file = root / "data" / "retrieval_eval.jsonl"
    output_dir = root / "outputs" / "ablation_study"

    if not eval_file.exists():
        print(f"Evaluation file not found: {eval_file}")
        print("Please run scripts/generate_retrieval_eval_dataset.py first")
        return

    print("="*80)
    print("RAG Retrieval System Ablation Study (Second Edition)")
    print("="*80)

    print("\nLoading evaluation dataset...")
    entries = load_jsonl(eval_file)
    print(f"Loaded {len(entries)} evaluation queries")

    # Limit queries for testing
    max_queries = os.getenv('ABLATION_MAX_QUERIES')
    if max_queries:
        entries = entries[:int(max_queries)]
        print(f"Limited to {len(entries)} queries for testing")

    all_results = {}

    # 1. E2E Configuration Ablation
    e2e_results = run_e2e_configuration_ablation(entries)
    all_results["e2e_config_ablation"] = e2e_results
    print_comparison_table(e2e_results, "End-to-End Configuration Comparison")

    # 2. Retrieval Stage Ablation
    stage_results = run_retrieval_stage_ablation(entries)
    all_results["retrieval_stage_ablation"] = stage_results

    # 3. candidate_k Sweep
    candidate_k_results = run_candidate_k_sweep(entries)
    all_results["candidate_k_sweep"] = candidate_k_results

    # 4. diversity_alpha Sweep
    diversity_alpha_results = run_diversity_alpha_sweep(entries)
    all_results["diversity_alpha_sweep"] = diversity_alpha_results

    # 5. llm_pool_k Sweep (NEW)
    llm_pool_k_results = run_llm_pool_k_sweep(entries)
    all_results["llm_pool_k_sweep"] = llm_pool_k_results

    # 6. stage_diversity_beta Sweep
    stage_beta_results = run_stage_diversity_beta_sweep(entries)
    all_results["stage_diversity_beta_sweep"] = stage_beta_results

    # Save all results
    summary = save_ablation_results(all_results, output_dir)
    
    # Save results as Markdown
    save_ablation_results_as_markdown(all_results, output_dir)

    print("\n" + "="*80)
    print("Ablation Study Complete!")
    print("="*80)
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()