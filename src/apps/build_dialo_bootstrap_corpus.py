# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Luis M. Minier / quantoniumos
"""Build a merged bootstrap corpus for DialoGPT-small training.

This combines the existing local corpora that are most useful for a lightweight
student model:

1. grand_curriculum_compact.jsonl
2. grand_curriculum.jsonl
3. multidomain_corpus.jsonl
4. domain_corpus.jsonl

The result is a single deduplicated JSONL with {"text": "..."} rows suitable
for direct use with `train_local_chat_lora.py --corpus`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_INPUTS = [
    "ai/training/datasets/grand_curriculum_compact.jsonl",
    "ai/training/datasets/grand_curriculum.jsonl",
    "ai/training/datasets/multidomain_corpus.jsonl",
    "ai/training/datasets/domain_corpus.jsonl",
]

_MOJIBAKE_REPLACEMENTS = {
    "Â²": "²",
    "Â³": "³",
    "Â·": "·",
    "Â±": "±",
    "Âµ": "µ",
    "â‰¥": ">=",
    "â‰¤": "<=",
    "â‰ ": "!=",
    "â†’": "->",
    "âˆž": "infinity",
    "âˆ‚": "partial",
    "âˆ†": "Delta",
    "Î": "Delta",
    "Î»": "lambda",
    "Î¼": "mu",
    "Î±": "alpha",
    "Î²": "beta",
    "Î³": "gamma",
    "Ï€": "pi",
    "â„": "hbar",
    "m/sÂ²": "m/s^2",
}


def _repair_mojibake(text: str) -> str:
    # Common case: UTF-8 bytes were decoded as Latin-1/CP1252.
    if not any(marker in text for marker in ("Â", "â", "Î", "Ï", "Ã")):
        return text
    repaired = text
    for _ in range(2):
        try:
            candidate = repaired.encode("latin-1", errors="ignore").decode("utf-8", errors="ignore")
        except Exception:
            break
        if not candidate or candidate == repaired:
            break
        repaired = candidate
        if not any(marker in repaired for marker in ("Â", "â", "Î", "Ï", "Ã")):
            break
    return repaired


def clean_text(text: str) -> str:
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    cleaned = _repair_mojibake(cleaned)
    for bad, good in _MOJIBAKE_REPLACEMENTS.items():
        cleaned = cleaned.replace(bad, good)
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def iter_jsonl(path: Path) -> Iterator[Dict[str, object]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                yield row


def stable_dedupe_rows(rows: Iterable[Dict[str, object]]) -> List[Dict[str, object]]:
    seen: set[str] = set()
    out: List[Dict[str, object]] = []
    for row in rows:
        text = row.get("text")
        if not isinstance(text, str):
            continue
        cleaned = clean_text(text)
        if not cleaned:
            continue
        digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        out.append({**row, "text": cleaned})
    return out


def write_jsonl(path: Path, rows: Iterable[Dict[str, object]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def resolve_input(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return (REPO_ROOT / path).resolve()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--input",
        action="append",
        default=[],
        help="Repeatable input JSONL path. Defaults to the 4 built-in corpora.",
    )
    ap.add_argument(
        "--out",
        default="ai/training/datasets/dialo_bootstrap_all.jsonl",
        help="Output merged JSONL path.",
    )
    args = ap.parse_args()

    inputs = [resolve_input(p) for p in (args.input or DEFAULT_INPUTS)]
    merged_rows: List[Dict[str, object]] = []
    source_counts: List[Tuple[str, int]] = []

    for path in inputs:
        if not path.is_file():
            raise SystemExit(f"Input corpus not found: {path}")
        rows = list(iter_jsonl(path))
        kept = 0
        for row in rows:
            text = row.get("text")
            if not isinstance(text, str) or not text.strip():
                continue
            if "source" in row:
                merged_rows.append(row)
            else:
                merged_rows.append({"text": text, "source": path.name})
            kept += 1
        source_counts.append((str(path), kept))

    deduped = stable_dedupe_rows(merged_rows)
    out_path = resolve_input(args.out)
    total_written = write_jsonl(out_path, deduped)

    print("Merged Dialo bootstrap corpus:")
    for source_path, count in source_counts:
        print(f"  {source_path}: {count} row(s)")
    print(f"  deduped total: {total_written}")
    print(f"  wrote: {out_path}")


if __name__ == "__main__":
    main()
