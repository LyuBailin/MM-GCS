from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import re

try:
    from api.rule_based_filtering import extract_lymph_node_metastasis
except ImportError:
    from rule_based_filtering import extract_lymph_node_metastasis


@dataclass(frozen=True)
class PathologyStructuredSignals:
    invasion_tokens: List[str]
    vascular_invasion: bool
    neural_invasion: bool
    ln_positive_count: Optional[int]
    distant_met: bool
    distant_nodes: bool

    def to_tokens(self) -> List[str]:
        tokens: List[str] = []
        tokens.extend(self.invasion_tokens)
        if self.vascular_invasion:
            tokens.append("VASCULAR_INVASION")
        if self.neural_invasion:
            tokens.append("NEURAL_INVASION")
        if self.ln_positive_count is not None:
            tokens.append(f"LN_POS_{int(self.ln_positive_count)}")
        if self.distant_nodes:
            tokens.append("DISTANT_NODES")
        if self.distant_met:
            tokens.append("DISTANT_MET")
        return tokens


def _contains_any(text: str, patterns: List[str]) -> bool:
    return any(p in text for p in patterns)


def extract_structured_signals(pathology_text: str) -> PathologyStructuredSignals:
    """Extract lightweight, interpretable signals from gastric pathology text.

    This is intentionally heuristic/rule-based so it remains explainable and
    does not require model downloads.
    """
    text = pathology_text or ""
    text_lower = text.lower()

    # invasion depth tokens (coarse)
    invasion_tokens: List[str] = []

    has_mucosa = _contains_any(text, ["黏膜固有层", "黏膜层", "粘膜层"]) or "mucosa" in text_lower or "lamina propria" in text_lower
    has_submucosa = _contains_any(text, ["黏膜下层", "粘膜下层"]) or "submucosa" in text_lower
    has_muscularis = _contains_any(text, ["肌层", "固有肌层"]) or "muscularis propria" in text_lower

    # handle negations for serosa/subserosa
    serosa_negative = _contains_any(text, ["未侵犯浆膜层", "未侵及浆膜层", "未累及浆膜层", "未穿透浆膜层", "浆膜层未受累", "浆膜未受累"])
    serosa_positive = re.search(r"(?<!未)(侵犯|侵及|累及|穿透|达|至)浆膜层", text) is not None
    has_serosa = serosa_positive or (("浆膜层" in text) and not serosa_negative) or ("serosa" in text_lower)

    subserosa_negative = _contains_any(text, ["未达浆膜下层", "未侵及浆膜下层", "未累及浆膜下层", "浆膜下层未受累"])
    subserosa_positive = re.search(r"(?<!未)(侵犯|侵及|累及)浆膜下层", text) is not None
    has_subserosa = subserosa_positive or (("浆膜下层" in text) and not subserosa_negative) or ("subserosa" in text_lower)

    has_adjacent_invasion = _contains_any(
        text,
        [
            "周围组织侵犯",
            "周围组织受累",
            "邻近器官侵犯",
            "胰腺侵犯",
            "肝被膜侵犯",
            "肝侵犯",
            "十二指肠累及",
            "结肠侵犯",
            "横结肠侵犯",
            "膈肌侵犯",
            "腹壁侵犯",
        ],
    )

    # choose tokens from shallow to deep (keep multiple if mentioned)
    if has_mucosa:
        invasion_tokens.append("INVASION_MUCOSA")
    if has_submucosa:
        invasion_tokens.append("INVASION_SUBMUCOSA")
    if has_muscularis:
        invasion_tokens.append("INVASION_MUSCULARIS")
    if has_subserosa:
        invasion_tokens.append("INVASION_SUBSEROSA")
    if has_serosa:
        invasion_tokens.append("INVASION_SEROSA")
    if has_adjacent_invasion:
        invasion_tokens.append("INVASION_ADJACENT")

    vascular_invasion = _contains_any(text, ["脉管侵犯", "脉管内瘤栓", "脉管内癌栓"]) or "vascular invasion" in text_lower
    neural_invasion = _contains_any(text, ["神经侵犯", "神经周围侵犯"]) or "perineural" in text_lower

    ln_positive_count = extract_lymph_node_metastasis(text)

    distant_nodes = _contains_any(
        text,
        ["远处淋巴结", "锁骨上淋巴结", "左锁骨上淋巴结", "腹主动脉淋巴结", "腹主动脉旁淋巴结", "主动脉旁淋巴结"],
    ) or _contains_any(text_lower, ["virchow", "supraclavicular", "para-aortic", "paraaortic"])

    distant_met = _contains_any(
        text,
        ["远处转移", "腹膜转移", "腹膜播散", "播散", "肝转移", "肺转移", "骨转移", "脑转移", "卵巢转移", "Krukenberg", "克鲁肯贝格"],
    ) or _contains_any(text_lower, ["metastasis", "metastases", "peritoneal", "dissemination", "distant"])

    return PathologyStructuredSignals(
        invasion_tokens=invasion_tokens,
        vascular_invasion=vascular_invasion,
        neural_invasion=neural_invasion,
        ln_positive_count=ln_positive_count,
        distant_met=distant_met,
        distant_nodes=distant_nodes,
    )


def structured_tokens(pathology_text: str) -> List[str]:
    return extract_structured_signals(pathology_text).to_tokens()


def structured_token_text(pathology_text: str) -> str:
    """Return tokens concatenated as a BM25-friendly string."""
    toks = structured_tokens(pathology_text)
    return " ".join(toks)

