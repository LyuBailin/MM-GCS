import argparse
import json
import os
import re
import zipfile
from typing import Any, Dict, List, Optional, Tuple
from xml.etree import ElementTree as ET

# Default paths (repo-relative)
DEFAULT_EXCEL_PATH = os.path.join("Gastric_Cancer_Dataset_2019_nac", "clinical_data.xlsx")
DEFAULT_OUTPUT_PATH = os.path.join("gastric-scan-next", "data", "clinical_data_2019_nac.json")


def safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    if s == "":
        return None
    try:
        return float(s)
    except Exception:
        return None


def safe_str(val: Any) -> str:
    if val is None:
        return ""
    s = str(val)
    return s.strip()


def safe_binary_int(val: Any) -> Optional[int]:
    f = safe_float(val)
    if f is None:
        return None
    if f in (0.0, 1.0):
        return int(f)
    s = safe_str(val).lower()
    if s in ("0", "neg", "negative", "false", "no", "n"):
        return 0
    if s in ("1", "pos", "positive", "true", "yes", "y"):
        return 1
    return None


def map_sex_2019(val: Any) -> str:
    b = safe_binary_int(val)
    if b is None:
        s = safe_str(val)
        if s in ("男", "m", "male", "1", "1.0"):
            return "Male"
        if s in ("女", "f", "female", "0", "0.0"):
            return "Female"
        return "Unknown"
    return "Male" if b == 1 else "Female"


def map_tumor_location_2019(val: Any) -> str:
    f = safe_float(val)
    if f is None:
        return "Unknown"
    mapping = {
        0: "Cardia/Fundus",
        1: "Body/Angle",
        2: "Antrum/Pylorus",
        3: "Multiple Sites",
    }
    return mapping.get(int(f), "Unknown")


def map_differentiation(val: Any) -> str:
    f = safe_float(val)
    if f is None:
        return "Unknown"
    mapping = {
        1: "Well Differentiated",
        2: "Moderately Differentiated",
        3: "Mod-Poorly Differentiated",
        4: "Poorly Differentiated",
        5: "Undetermined",
    }
    return mapping.get(int(f), "Unknown")


def map_t_stage_from_code(val: Any) -> str:
    f = safe_float(val)
    if f is None:
        return ""
    mapping = {1: "T1", 2: "T2", 3: "T3", 4: "T4a", 5: "T4b"}
    return mapping.get(int(f), "")


def map_n_stage_binary(val: Any) -> str:
    b = safe_binary_int(val)
    if b is None:
        return "Unknown"
    return "N1" if b == 1 else "N0"


def normalize_patient_key(anon_id: Any) -> str:
    s = safe_str(anon_id)
    if not s:
        return ""
    m = re.search(r"GC\d{4}-(\d+)", s, flags=re.IGNORECASE)
    if m:
        return str(int(m.group(1)))
    if re.fullmatch(r"\d+", s):
        return str(int(s))
    return s


def _excel_col_to_index(col_letters: str) -> int:
    idx = 0
    for ch in col_letters:
        idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
    return idx - 1


def _split_cell_ref(cell_ref: str) -> Tuple[str, str]:
    col = "".join(ch for ch in cell_ref if ch.isalpha())
    row = "".join(ch for ch in cell_ref if ch.isdigit())
    return col, row


def _read_inline_str(cell: ET.Element, ns: str) -> str:
    # inlineStr can contain multiple <t> nodes (rich text)
    texts = []
    for t in cell.findall(f".//{{{ns}}}t"):
        if t.text:
            texts.append(t.text)
    return "".join(texts).strip()


def read_xlsx_sheet_as_rows(excel_path: str, sheet_name: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Minimal .xlsx reader (stdlib only) for simple tables.
    Supports inline strings + numeric values (the format used by this dataset).
    """
    with zipfile.ZipFile(excel_path) as z:
        workbook_xml = z.read("xl/workbook.xml").decode("utf-8")
        rels_xml = z.read("xl/_rels/workbook.xml.rels").decode("utf-8")

        wb_ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
        rels_ns = "http://schemas.openxmlformats.org/package/2006/relationships"
        wb_root = ET.fromstring(workbook_xml)
        rels_root = ET.fromstring(rels_xml)

        rid_to_target: Dict[str, str] = {}
        for rel in rels_root.findall(f".//{{{rels_ns}}}Relationship"):
            rid = rel.attrib.get("Id", "")
            target = rel.attrib.get("Target", "")
            if rid and target:
                rid_to_target[rid] = target.lstrip("/")

        sheets = []
        for sheet in wb_root.findall(f".//{{{wb_ns}}}sheet"):
            name = sheet.attrib.get("name", "")
            rid = sheet.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id", "")
            target = rid_to_target.get(rid, "")
            if target:
                sheets.append((name, target))

        if not sheets:
            raise RuntimeError("No worksheets found in Excel file.")

        chosen_target = sheets[0][1]
        if sheet_name:
            for name, target in sheets:
                if name == sheet_name:
                    chosen_target = target
                    break

        sheet_xml = z.read(chosen_target).decode("utf-8")
        sheet_root = ET.fromstring(sheet_xml)
        ns = wb_ns

        all_rows: List[List[Any]] = []
        for row in sheet_root.findall(f".//{{{ns}}}sheetData/{{{ns}}}row"):
            row_vals: Dict[int, Any] = {}
            for cell in row.findall(f"{{{ns}}}c"):
                ref = cell.attrib.get("r", "")
                if not ref:
                    continue
                col_letters, _ = _split_cell_ref(ref)
                if not col_letters:
                    continue
                col_idx = _excel_col_to_index(col_letters)

                cell_type = cell.attrib.get("t")
                if cell_type == "inlineStr":
                    row_vals[col_idx] = _read_inline_str(cell, ns)
                    continue

                v_el = cell.find(f"{{{ns}}}v")
                if v_el is None or v_el.text is None:
                    row_vals[col_idx] = None
                    continue

                raw = v_el.text.strip()
                if cell_type in (None, "n"):
                    row_vals[col_idx] = safe_float(raw)
                else:
                    row_vals[col_idx] = raw

            if row_vals:
                max_idx = max(row_vals.keys())
                dense = [None] * (max_idx + 1)
                for i, v in row_vals.items():
                    dense[i] = v
                all_rows.append(dense)

        if not all_rows:
            return []

        header = [safe_str(v) for v in all_rows[0]]
        header_to_idx = {h: i for i, h in enumerate(header) if h}
        out_rows: List[Dict[str, Any]] = []
        for dense in all_rows[1:]:
            row_dict = {}
            for h, i in header_to_idx.items():
                row_dict[h] = dense[i] if i < len(dense) else None
            out_rows.append(row_dict)
        return out_rows


def first_present(row: Dict[str, Any], keys: List[str]) -> Any:
    for k in keys:
        if k in row:
            v = row.get(k)
            if v is not None and safe_str(v) != "":
                return v
    for k in keys:
        if k in row:
            return row.get(k)
    return None


def process_excel_2019(excel_path: str, output_path: str) -> None:
    print(f"Reading Excel: {excel_path}")
    rows = read_xlsx_sheet_as_rows(excel_path, sheet_name="Clinical Data")
    print(f"Total rows: {len(rows)}")

    clinical_data: Dict[str, Any] = {}
    duplicates = 0

    for row in rows:
        anon_id = first_present(row, ["ID (Anonymous)", "ID"])
        patient_key = normalize_patient_key(anon_id)
        if not patient_key:
            continue

        t_stage = safe_str(first_present(row, ["T Stage (pT)", "T Stage", "pT"]))
        pt_code = first_present(row, ["pT Code (1-5)", "pT Code"])
        if not t_stage:
            t_stage = map_t_stage_from_code(pt_code)

        data = {
            "age": safe_float(first_present(row, ["Age (yr)", "Age"])),
            "sex": map_sex_2019(first_present(row, ["Sex (0=F,1=M)", "Sex"])),
            "tumorSize": {
                "length": safe_float(first_present(row, ["Tumor Long Diam (cm)", "Tumor Long Diam"])),
                "thickness": safe_float(first_present(row, ["Tumor Short Diam (cm)", "Tumor Short Diam"])),
            },
            "location": map_tumor_location_2019(
                first_present(
                    row,
                    [
                        "Location (0=Cardia/Fundus,1=Body/Angle,2=Antrum/Pylorus,3=Multi)",
                        "Location",
                    ],
                )
            ),
            "biomarkers": {
                "cea": None,
                "ca199": None,
                "cea_positive": safe_binary_int(first_present(row, ["CEA (0=neg,1=pos)", "CEA"])) == 1,
                "ca199_positive": safe_binary_int(first_present(row, ["CA19-9 (0=neg,1=pos)", "CA19-9", "CA19-9 "])) == 1,
            },
            "pathology": {
                "type": safe_str(first_present(row, ["Pathology"])),
                "differentiation": map_differentiation(
                    first_present(row, ["Differentiation (1=well..4=poor)", "Differentiation"])
                ),
                "lauren": safe_str(
                    safe_float(first_present(row, ["Lauren Type (1=Intestinal,2=Diffuse,3=Mixed)", "Lauren Type"]))
                    if first_present(row, ["Lauren Type (1=Intestinal,2=Diffuse,3=Mixed)", "Lauren Type"]) is not None
                    else ""
                ),
                "pT": t_stage,
                "pN": map_n_stage_binary(first_present(row, ["N (0=neg,1=pos)", "N"])),
                "pM": safe_str(int(safe_binary_int(first_present(row, ["M (0=neg,1=pos)", "M"])) or 0))
                if safe_binary_int(first_present(row, ["M (0=neg,1=pos)", "M"])) is not None
                else "",
                "pStage": safe_str(
                    int(safe_float(first_present(row, ["pStage (1=I..4=IV)", "pStage"])) or 0)
                )
                if safe_float(first_present(row, ["pStage (1=I..4=IV)", "pStage"])) is not None
                else "",
            },
            "ultrasoundReport": safe_str(first_present(row, ["Ultrasound Report", "Ultrasound report"])),
        }

        if patient_key in clinical_data:
            duplicates += 1
        clinical_data[patient_key] = data

    print(f"Processed {len(clinical_data)} patients. (duplicates overwritten: {duplicates})")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(clinical_data, f, ensure_ascii=False, indent=2)
    print(f"Saved to: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert 2019 clinical_data.xlsx to JSON (stdlib only).")
    parser.add_argument("--excel", default=DEFAULT_EXCEL_PATH, help="Path to clinical_data.xlsx")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH, help="Output JSON path")
    args = parser.parse_args()
    process_excel_2019(args.excel, args.output)


if __name__ == "__main__":
    main()
