"""Line coverage per top-level package from a coverage.xml (Cobertura), as a Markdown table.

    python scripts/coverage_by_package.py coverage.xml >> "$GITHUB_STEP_SUMMARY"
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from collections import defaultdict


def by_package(xml_path: str) -> dict[str, tuple[int, int]]:
    root = ET.parse(xml_path).getroot()
    totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for cls in root.iter("class"):
        parts = cls.get("filename", "").replace("\\", "/").split("/")
        if "vexel" in parts:
            parts = parts[parts.index("vexel") + 1 :]
        key = "/".join(parts[:2]) if parts[:1] == ["packs"] or parts[:1] == ["ui"] and len(parts) > 2 else parts[0]
        key = key.removesuffix(".py")
        lines = cls.find("lines")
        for line in lines.iter("line") if lines is not None else []:
            totals[key][0] += 1
            totals[key][1] += int(line.get("hits", "0")) > 0
    return {k: (v[0], v[1]) for k, v in totals.items()}


def main(argv: list[str]) -> int:
    rows = sorted(by_package(argv[1] if len(argv) > 1 else "coverage.xml").items(), key=lambda kv: kv[1][1] / max(kv[1][0], 1))
    total = sum(n for n, _ in (v for _, v in rows)), sum(h for _, h in (v for _, v in rows))
    print("## Coverage by package\n\n| package | lines | covered |\n|---|---:|---:|")
    for k, (n, h) in rows:
        print(f"| {k} | {n} | {h / max(n, 1):.0%} |")
    print(f"| **all** | {total[0]} | **{total[1] / max(total[0], 1):.0%}** |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
