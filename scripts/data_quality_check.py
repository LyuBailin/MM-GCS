#!/usr/bin/env python3
"""
Simple data quality checks for `data/patient_vectors`.

Checks performed:
- Detects presence of common Chroma files (sqlite) and reports.
- Scans for JSON exports and validates required metadata fields:
  `numeric_dim`, `text_dim`, `combined_vector_dim`.

Usage:
  python scripts/data_quality_check.py
"""
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent.parent
VECTORS_DIR = ROOT / "data" / "patient_vectors"


def check_chroma_files(d):
    found = []
    for name in ("chroma.sqlite3", "chroma.db", "chroma.sqlite"):
        if (d / name).exists():
            found.append(name)
    return found


def scan_json_exports(d):
    results = []
    for p in d.glob("**/*.json"):
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            results.append((str(p), False, f"json read error: {e}"))
            continue

        # Expect either dict of patients or list of entries
        # Validate metadata for at least one entry
        ok = True
        msg = "ok"

        def validate_meta(meta):
            required = ("numeric_dim", "text_dim", "combined_vector_dim")
            return all(k in meta for k in required)

        try:
            if isinstance(data, dict):
                # assume {patient_id: {..}}
                for pid, rec in list(data.items())[:5]:
                    meta = rec if isinstance(rec, dict) else {}
                    if not validate_meta(meta):
                        ok = False
                        msg = f"missing metadata keys in {pid}"
                        break
            elif isinstance(data, list):
                for rec in data[:5]:
                    meta = rec.get("metadata") if isinstance(rec, dict) else {}
                    if not validate_meta(meta):
                        ok = False
                        msg = "missing metadata keys in list entry"
                        break
            else:
                ok = False
                msg = "unknown json structure"
        except Exception as e:
            ok = False
            msg = f"validation error: {e}"

        results.append((str(p), ok, msg))

    return results


def main():
    print(f"Checking vectors directory: {VECTORS_DIR}")
    if not VECTORS_DIR.exists():
        print("No patient_vectors directory found. Skipping checks.")
        return 1

    chroma = check_chroma_files(VECTORS_DIR)
    if chroma:
        print("Found Chroma files:")
        for f in chroma:
            print(" -", f)
    else:
        print("No Chroma sqlite file detected in patient_vectors.")

    json_results = scan_json_exports(VECTORS_DIR)
    if not json_results:
        print("No JSON exports found under patient_vectors.")
    else:
        print("JSON export checks:")
        for path, ok, msg in json_results:
            status = "OK" if ok else "FAIL"
            print(f" - {status}: {path} -> {msg}")

    # Exit code 0 for success (no FAILs), 2 for failures
    if any(not ok for _, ok, _ in json_results):
        return 2
    return 0


if __name__ == "__main__":
    code = main()
    sys.exit(code)
