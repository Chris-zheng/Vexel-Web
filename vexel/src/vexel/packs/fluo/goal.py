"""用文字描述 for fluorescence: a sentence (Chinese or English) to one of the ready-made workflows.

Offline keyword rules, checked from the most specific question to the most general, so "count the
FISH spots in each nucleus" is spot counting, not nucleus counting. Returns the workflow and why,
or ``None`` with what was not understood; a channel named in the sentence is returned with it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# (workflow, pattern, why) - the first match wins
RULES: list[tuple[str, str, str]] = [
    ("viability", r"活\s*/?\s*死|死活|存活|活细胞|死细胞|calcein|\bpi\b|ethd|7-?aad|sytox|viab|live\s*/?\s*dead|dead cells?|cytotox",
     "提到活/死或存活率（活细胞、死细胞染料）"),
    ("coloc", r"共定位|重叠|重合|colocali[sz]|co-?locali[sz]|pearson|manders|overlap",
     "提到共定位（Pearson、Manders、两个通道重叠）"),
    ("spots", r"斑点|亮点|焦点|灶|fish|foci|focus|puncta|spots?|囊泡|vesicle|γ-?h2ax|gamma-?h2ax|颗粒数",
     "提到斑点或焦点（FISH、γH2AX、囊泡）"),
    ("translocation", r"转位|入核|核转移|核质比|核/质|核质|translocat|nuclear\s*/?\s*cytoplasm|n\s*/\s*c\s*ratio|nf-?κb|nf-?kb",
     "提到核质转位或核/质强度比"),
    ("positivity", r"阳性|阴性|阳性率|双阳|单阳|表达比例|positiv|negativ|percent(age)? of .*cells|gate|门控",
     "提到阳性、阴性或阳性比例"),
    ("cells", r"强度|荧光值|ctcf|胞质|细胞面积|细胞形态|单细胞|intensit|cytoplasm|cell (area|shape|size)|per cell|每个细胞",
     "提到每个细胞的强度、面积或形态"),
    ("nuclei", r"细胞核|核计数|核数|计数|数一数|多少个?细胞|nuclei|nucleus|count|how many",
     "提到计数或细胞核"),
]  # fmt: skip


@dataclass
class Choice:
    workflow: str | None
    reasons: list[str] = field(default_factory=list)
    channel: str | None = None  # a channel the sentence names, when it names one of ``names``


def workflow_from_words(text: str, names: list[str] | tuple[str, ...] = ()) -> Choice:
    """The workflow a sentence asks for; ``names`` are the image's channel names (to find one it mentions)."""
    t = (text or "").strip()
    if not t:
        return Choice(None, ["没有描述"])
    low = t.lower()
    channel = next((n for n in sorted(names, key=len, reverse=True) if n and n.lower() in low), None)
    for key, pattern, why in RULES:
        if re.search(pattern, low, re.I):
            reasons = [why] + ([f"通道：{channel}"] if channel else [])
            return Choice(key, reasons, channel)
    return Choice(None, ["没有认出要测什么：试试“数细胞核”“每个细胞的强度”“阳性比例”“斑点计数”“共定位”“活/死”"], channel)


__all__ = ["RULES", "Choice", "workflow_from_words"]
