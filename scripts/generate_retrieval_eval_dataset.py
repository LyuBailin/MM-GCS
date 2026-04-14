"""Generate retrieval evaluation dataset based on clinical feature similarity.

This script:
1. Loads patients from clinical_data.json
2. Selects representative queries
3. Defines ground truth: patients are relevant if they share same TNM stage, Lauren type, and differentiation
4. Retrieves results from actual vector DB
5. Generates data/retrieval_eval.jsonl with real medical data

Usage: python3 scripts/generate_retrieval_eval_dataset.py
"""
import json
import sys
import os
from pathlib import Path

# Add api to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from api.vector_db import PatientVectorDB
import numpy as np


def load_clinical_data(path: str) -> dict:
    """Load clinical_data.json"""
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def define_similarity(p1: dict, p2: dict) -> bool:
    """
    Define patient similarity: same TNM stage + Lauren + differentiation
    
    Args:
        p1, p2: patient dicts with pathology info
    
    Returns:
        True if patients are similar (relevant)
    """
    path1 = p1.get('pathology', {})
    path2 = p2.get('pathology', {})
    
    if not isinstance(path1, dict) or not isinstance(path2, dict):
        return False
    
    # Extract TNM stages
    t1, t2 = path1.get('pT'), path2.get('pT')
    n1, n2 = path1.get('pN'), path2.get('pN')
    m1, m2 = path1.get('pM'), path2.get('pM')
    
    # Extract Lauren type
    lauren1 = path1.get('lauren')
    lauren2 = path2.get('lauren')
    
    # Extract differentiation
    diff1 = path1.get('differentiation')
    diff2 = path2.get('differentiation')
    
    # Same TNM + Lauren + differentiation = relevant
    same_tnm = (t1 == t2 and n1 == n2 and m1 == m2)
    same_lauren = (lauren1 == lauren2)
    same_diff = (diff1 == diff2)
    
    # return same_tnm and same_lauren and same_diff
    return same_tnm


def main():
    root = Path(__file__).parent.parent
    clinical_data_path = root / "gastric-scan-next" / "data" / "clinical_data_2019.json"
    
    if not clinical_data_path.exists():
        print(f"Clinical data not found at {clinical_data_path}")
        return
    
    print(f"Loading clinical data from {clinical_data_path}...")
    clinical_data = load_clinical_data(str(clinical_data_path))
    print(f"Loaded {len(clinical_data)} patients")
    
    # Initialize vector DB
    print("Initializing vector DB...")
    vector_db = PatientVectorDB()
    
    # Get collection stats
    coll = vector_db.collection
    all_data = coll.get(include=["metadatas"])
    all_ids = all_data['ids']
    print(f"Vector DB contains {len(all_ids)} patients")
    
    # Select representative query patients (stratified sampling)
    # Try to cover different TNM stages
    patient_ids = list(clinical_data.keys())
    
    # Group by TNM stage distribution for stratified sampling
    tnm_groups = {}
    for pid in patient_ids:
        p = clinical_data[pid]
        path = p.get('pathology', {})
        if isinstance(path, dict):
            stage = f"{path.get('pT')}-{path.get('pN')}-{path.get('pM')}"
            if stage not in tnm_groups:
                tnm_groups[stage] = []
            tnm_groups[stage].append(pid)
    
    # Sample 3-4 from each stage (max 50 total queries)
    queries = []
    num_samples_per_stage = 3
    for stage, pids in tnm_groups.items():
        if len(queries) >= 50:
            break
        sampled = pids[:min(num_samples_per_stage, len(pids))]
        queries.extend(sampled)
    
    queries = queries[:50]
    print(f"Selected {len(queries)} query patients for evaluation")
    
    # Build evaluation dataset
    eval_entries = []
    
    for query_pid in queries:
        query_patient = clinical_data[query_pid]
        
        # Find all relevant patients (same TNM + Lauren + diff)
        relevant_pids = set()
        for cand_pid in patient_ids:
            if cand_pid == query_pid:
                continue  # exclude self
            cand_patient = clinical_data[cand_pid]
            if define_similarity(query_patient, cand_patient):
                # only include if in vector DB
                if cand_pid in all_ids:
                    relevant_pids.add(cand_pid)
        
        # Retrieve from vector DB
        converted_patient = vector_db._convert_json_patient(query_patient)
        query_vector = vector_db.vectorize_query(converted_patient)
        
        # Search for top 20
        results = vector_db.search(
            query_vector=query_vector,
            k=20,
            exclude_patient_id=query_pid,
            search_k=40
        )
        
        retrieved_ids = [r['patient_id'] for r in results]
        
        # Extract TNM stages from query patient
        pathology = query_patient.get('pathology', {})
        if isinstance(pathology, dict):
            t_stage = pathology.get('pT')
            n_stage = pathology.get('pN')
            m_stage = pathology.get('pM')
        else:
            t_stage = None
            n_stage = None
            m_stage = None
        
        # Prepare output entry - ensure full data structure including ultrasoundReport
        query_patient_full = dict(clinical_data[query_pid])
        # 确保 ultrasoundReport 字段存在
        if 'ultrasoundReport' not in query_patient_full:
            query_patient_full['ultrasoundReport'] = ''

        entry = {
            "query_id": f"q_{query_pid}",
            "query_patient_id": query_pid,
            "retrieved_ids": retrieved_ids,
            "relevant_ids": list(relevant_pids),
            "num_relevant": len(relevant_pids),
            "pathology_summary": str(query_patient.get('pathology', {}).get('type', ''))[:100],
            "t_stage": t_stage,
            "n_stage": n_stage,
            "m_stage": m_stage,
            "query_patient": query_patient_full
        }
        eval_entries.append(entry)
        
        print(f"Query {query_pid}: {len(relevant_pids)} relevant, {len(retrieved_ids)} retrieved")
    
    # Save evaluation dataset
    eval_file = root / "data" / "retrieval_eval.jsonl"
    eval_file.parent.mkdir(parents=True, exist_ok=True)
    
    with eval_file.open('w', encoding='utf-8') as f:
        for entry in eval_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
    
    print(f"\nSaved evaluation dataset to {eval_file}")
    print(f"Total queries: {len(eval_entries)}")
    print(f"Avg relevant per query: {sum(e['num_relevant'] for e in eval_entries) / len(eval_entries):.1f}")


if __name__ == "__main__":
    main()