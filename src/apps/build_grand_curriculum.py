# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Luis M. Minier / quantoniumos
"""Build the grand curriculum corpus for Qwen3 LoRA training.

Assembles every knowledge source available into one deduplicated, sanitized,
Qwen3-formatted JSONL corpus:

  1. Your chat logs           — real conversations, instruction-following signal
  2. Repo docs + code         — RFT theory, architecture, algorithms, theorems
  3. arXiv abstracts          — AI/ML/math/physics/CS frontiers (if network available)
  4. Reasoning templates      — chain-of-thought scaffolds across every domain
  5. Tool-use demonstrations  — agent tool-call examples for search/read/train_self/web

Output: ai/training/datasets/grand_curriculum.jsonl
Usage:
  python src/apps/build_grand_curriculum.py
  python src/apps/build_grand_curriculum.py --no_arxiv   # offline/airgapped
  python src/apps/build_grand_curriculum.py --model Qwen/Qwen3-1.7B

Then train:
  python src/apps/train_local_chat_lora.py \\
    --model Qwen/Qwen3-1.7B \\
    --corpus ai/training/datasets/grand_curriculum.jsonl \\
    --out ai/training/models/grand_lora \\
    --epochs 3 --max_seq_len 1024 --lora_r 32 --lora_alpha 64
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.apps.training_guardrails import GuardrailPolicy, sanitize_corpus_rows

# ---------------------------------------------------------------------------
# Qwen3 chat template helpers
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_AGENT = (
    "You are a highly capable AI agent embedded in the QuantoniumOS research system. "
    "You have deep expertise in mathematics, physics, computer science, machine learning, "
    "algorithms, logic, reasoning, writing, and code. "
    "You can use tools: search_repo, read_file, list_files, train_self, web_search, web_fetch. "
    "Call tools with a JSON object: {\"tool\":\"<name>\",\"args\":{...}}. "
    "Think step by step. Show your reasoning before answering. "
    "Refuse arbitrary system commands, external network access outside the allowlist, "
    "and private IP access."
)

SYSTEM_PROMPT_BASE = (
    "You are a highly capable AI assistant with deep expertise in mathematics, physics, "
    "computer science, machine learning, algorithms, logic, reasoning, writing, and code. "
    "Think step by step. Show your reasoning before answering."
)


def _qwen_format(system: str, user: str, assistant: str) -> str:
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n{assistant}<|im_end|>"
    )


# ---------------------------------------------------------------------------
# 1. Chat log pairs
# ---------------------------------------------------------------------------

def load_chat_pairs(log_glob: str, max_pairs: int) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    for path in sorted(glob.glob(log_glob)):
        last_user = None
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    t = obj.get("type")
                    if t == "user":
                        last_user = str(obj.get("text", "")).strip()
                    elif t == "assistant" and last_user:
                        asst = str(obj.get("text", "")).strip()
                        if asst:
                            pairs.append((last_user, asst))
                        last_user = None
                    if len(pairs) >= max_pairs:
                        return pairs
        except Exception:
            continue
    return pairs


# ---------------------------------------------------------------------------
# 2. Repo docs + code
# ---------------------------------------------------------------------------

_REPO_EXTS = {".md", ".txt", ".py", ".rst"}
_REPO_SKIP_DIRS = {
    ".git", ".venv", "__pycache__", ".pytest_cache", "node_modules",
    "ai/training/models", "ai/hf_cache", "logs",
}


def iter_repo_texts(root: Path, max_files: int) -> Iterator[str]:
    count = 0
    for p in sorted(root.rglob("*")):
        if count >= max_files:
            break
        if not p.is_file():
            continue
        if p.suffix not in _REPO_EXTS:
            continue
        parts = set(p.relative_to(root).parts)
        if parts & _REPO_SKIP_DIRS:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="replace").strip()
        except Exception:
            continue
        if len(text) < 80:
            continue
        yield f"# File: {p.relative_to(root)}\n\n{text}"
        count += 1


# ---------------------------------------------------------------------------
# 3. arXiv abstracts
# ---------------------------------------------------------------------------

_ARXIV_API = "https://export.arxiv.org/api/query"
_ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
_OPEN_NS = {"opensearch": "http://a9.com/-/spec/opensearch/1.1/"}


def _fetch_arxiv_page(query: str, start: int, batch: int, timeout: int) -> str:
    params = urllib.parse.urlencode({
        "search_query": query,
        "start": start,
        "max_results": batch,
        "sortBy": "lastUpdatedDate",
        "sortOrder": "descending",
    })
    url = f"{_ARXIV_API}?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "quantoniumos-grand-curriculum/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def fetch_arxiv_rows(
    categories: List[str],
    max_records: int,
    batch_size: int = 100,
    sleep_sec: float = 3.0,
    timeout: int = 45,
) -> List[Dict]:
    cat_expr = " OR ".join(f"cat:{c}" for c in categories)
    query = f"({cat_expr})"
    seen: Set[str] = set()
    rows: List[Dict] = []
    start = 0
    while len(rows) < max_records:
        page = min(batch_size, max_records - len(rows))
        try:
            xml = _fetch_arxiv_page(query, start, page, timeout)
        except Exception as e:
            print(f"  arXiv fetch stopped: {e}")
            break
        root = ET.fromstring(xml)
        entries = root.findall("atom:entry", _ATOM_NS)
        if not entries:
            break
        for entry in entries:
            eid = (entry.findtext("atom:id", default="", namespaces=_ATOM_NS) or "").strip()
            if not eid or eid in seen:
                continue
            seen.add(eid)
            title = " ".join((entry.findtext("atom:title", default="", namespaces=_ATOM_NS) or "").split())
            abstract = " ".join((entry.findtext("atom:summary", default="", namespaces=_ATOM_NS) or "").split())
            cats = [c.attrib.get("term", "") for c in entry.findall("atom:category", _ATOM_NS)]
            if not title or not abstract:
                continue
            text = f"Title: {title}\nCategories: {', '.join(cats)}\nAbstract: {abstract}"
            rows.append({"text": text, "source": "arxiv", "entry_id": eid})
            if len(rows) >= max_records:
                break
        print(f"  arXiv: fetched start={start} entries={len(entries)} kept={len(rows)}")
        if len(entries) < page:
            break
        start += len(entries)
        time.sleep(sleep_sec)
    return rows


# ---------------------------------------------------------------------------
# 4. Reasoning templates (chain-of-thought scaffolds, all domains)
# ---------------------------------------------------------------------------

_REASONING_TEMPLATES: List[Tuple[str, str]] = [
    # Math
    (
        "Solve step by step: What is the derivative of x^3 * sin(x)?",
        "Let me apply the product rule step by step.\n"
        "Let u = x^3 and v = sin(x).\n"
        "Then u' = 3x^2 and v' = cos(x).\n"
        "Product rule: d/dx[uv] = u'v + uv'\n"
        "= 3x^2 * sin(x) + x^3 * cos(x)\n"
        "Answer: **3x²sin(x) + x³cos(x)**",
    ),
    (
        "Prove that the sum of two even integers is even.",
        "Let a = 2m and b = 2n for integers m, n.\n"
        "Then a + b = 2m + 2n = 2(m + n).\n"
        "Since (m + n) is an integer, a + b is divisible by 2.\n"
        "Therefore a + b is even. QED.",
    ),
    (
        "What is the time complexity of binary search and why?",
        "Binary search repeatedly halves the search space.\n"
        "Starting with n elements: after k steps, n / 2^k elements remain.\n"
        "We stop when n / 2^k = 1, so k = log₂(n).\n"
        "Time complexity: **O(log n)**.",
    ),
    # Physics
    (
        "Explain why a ball thrown horizontally still falls with the same acceleration as one dropped vertically.",
        "Gravity acts only in the vertical direction.\n"
        "The horizontal throw adds horizontal velocity, not vertical.\n"
        "Both balls experience the same downward acceleration g = 9.8 m/s².\n"
        "The motions are independent — this is the principle of superposition of motion.\n"
        "Both hit the ground at the same time if released from the same height.",
    ),
    (
        "What is the Heisenberg uncertainty principle?",
        "The uncertainty principle states: Δx · Δp ≥ ℏ/2\n"
        "where Δx is position uncertainty, Δp is momentum uncertainty, ℏ = h/(2π).\n"
        "This is not a measurement limitation — it is a fundamental property of quantum states.\n"
        "A particle cannot simultaneously have a precisely defined position and momentum.\n"
        "The more localized the wavefunction (small Δx), the more spread in momentum space (large Δp).",
    ),
    # Computer science
    (
        "Explain the difference between TCP and UDP.",
        "TCP (Transmission Control Protocol):\n"
        "- Connection-oriented: establishes a handshake before data transfer.\n"
        "- Reliable: guarantees delivery, ordering, and error checking.\n"
        "- Slower due to overhead.\n"
        "- Used for: HTTP, email, file transfer.\n\n"
        "UDP (User Datagram Protocol):\n"
        "- Connectionless: no handshake, fire and forget.\n"
        "- Unreliable: no delivery guarantee or ordering.\n"
        "- Faster with less overhead.\n"
        "- Used for: streaming, gaming, DNS, VoIP.",
    ),
    (
        "Write a Python function to check if a string is a palindrome.",
        "def is_palindrome(s: str) -> bool:\n"
        "    # Normalize: lowercase, letters only\n"
        "    cleaned = ''.join(c.lower() for c in s if c.isalnum())\n"
        "    return cleaned == cleaned[::-1]\n\n"
        "# Examples\n"
        "assert is_palindrome('racecar') == True\n"
        "assert is_palindrome('A man a plan a canal Panama') == True\n"
        "assert is_palindrome('hello') == False",
    ),
    # Machine learning
    (
        "Explain what a transformer attention mechanism does, step by step.",
        "Attention computes a weighted sum of values, where weights come from query-key similarity.\n\n"
        "Step 1: For each token, compute Q (query), K (key), V (value) via learned linear projections.\n"
        "Step 2: Compute attention scores: score(Q, K) = Q · Kᵀ / √d_k\n"
        "Step 3: Apply softmax to get attention weights (sum to 1).\n"
        "Step 4: Weighted sum of V vectors: output = softmax(QKᵀ/√d_k) · V\n\n"
        "This lets each token 'attend' to any other token in the sequence, capturing long-range dependencies.\n"
        "Multi-head attention runs this h times in parallel with different projections, then concatenates.",
    ),
    (
        "What is overfitting and how do you prevent it?",
        "Overfitting occurs when a model memorizes training data instead of learning general patterns.\n"
        "Signs: low training loss, high validation loss.\n\n"
        "Prevention strategies:\n"
        "1. Regularization (L1, L2) — penalize large weights.\n"
        "2. Dropout — randomly zero activations during training.\n"
        "3. Early stopping — stop when validation loss stops improving.\n"
        "4. More training data — harder to memorize a larger dataset.\n"
        "5. Data augmentation — create synthetic variations.\n"
        "6. Reduce model complexity — fewer parameters.",
    ),
    # Logic / reasoning
    (
        "All mammals are warm-blooded. Whales are mammals. What can we conclude?",
        "This is a syllogism:\n"
        "Premise 1: All mammals are warm-blooded.\n"
        "Premise 2: Whales are mammals.\n"
        "Conclusion: Therefore, whales are warm-blooded.\n\n"
        "This is valid deductive reasoning — the conclusion necessarily follows from the premises.",
    ),
    (
        "A farmer has 17 sheep. All but 9 die. How many sheep are left?",
        "The phrase 'all but 9' means '9 remain'.\n"
        "So 9 sheep are left.\n"
        "This is a reading comprehension trap — 'all but 9 die' = 9 survive.",
    ),
    # Code reasoning
    (
        "What does this Python code do?\n\nresult = [x**2 for x in range(10) if x % 2 == 0]",
        "This is a list comprehension.\n"
        "range(10) generates 0 through 9.\n"
        "The condition `if x % 2 == 0` keeps only even numbers: 0, 2, 4, 6, 8.\n"
        "x**2 squares each one: 0, 4, 16, 36, 64.\n"
        "result = [0, 4, 16, 36, 64]",
    ),
    (
        "Explain the difference between a list and a generator in Python.",
        "List: stores all elements in memory at once. Eager evaluation.\n"
        "  my_list = [x**2 for x in range(1000000)]  # uses ~8MB RAM\n\n"
        "Generator: yields elements one at a time. Lazy evaluation.\n"
        "  my_gen = (x**2 for x in range(1000000))   # uses ~112 bytes RAM\n\n"
        "Use lists when you need random access or multiple passes.\n"
        "Use generators when processing large sequences or streams.",
    ),
    # Tool use demonstrations
    (
        'Search the repo for how RFTMW compression works.',
        '{"tool":"search_repo","args":{"query":"RFTMWMemoryLayer","max_results":20}}\n\n'
        "Based on the search results, RFTMW compression works by ingesting model weight tensors "
        "and routing each through entropy-based selection: high-entropy tensors are compressed "
        "using RFT (a DCT-like basis), low-entropy ones are int8-quantized, and the rest are skipped.",
    ),
    (
        'What files are in the engine directory?',
        '{"tool":"list_files","args":{"dir":"quantonium_os_src/engine","max_items":50}}\n\n'
        "The engine directory contains the core RFTMW inference and memory modules.",
    ),
    (
        "Train yourself on our recent conversations to get better.",
        '{"tool":"train_self","args":{"model_id":"Qwen/Qwen3-1.7B","max_pairs":2000,"epochs":2,"out":""}}\n\n'
        "Self-training started. I'll learn from our recent chat history. "
        "Restart me with QUANTONIUM_LORA_PATH set when training completes.",
    ),
    # Writing / communication
    (
        "Explain the concept of entropy to a 10-year-old.",
        "Imagine you have a new deck of cards, perfectly sorted by suit and number.\n"
        "That's very organized — low entropy.\n"
        "Now shuffle the deck randomly. It's all mixed up — high entropy.\n"
        "Entropy is a measure of disorder or randomness.\n"
        "In nature, things tend to go from ordered to disordered over time (2nd law of thermodynamics).\n"
        "It's easier to mess things up than to put them back perfectly.",
    ),
    (
        "Write a clear technical explanation of why gradient descent works.",
        "Gradient descent minimizes a loss function by iteratively moving in the direction of steepest descent.\n\n"
        "The gradient ∇L(θ) points in the direction of greatest increase of the loss.\n"
        "By moving opposite to the gradient — θ ← θ - η·∇L(θ) — we decrease the loss.\n"
        "η (learning rate) controls step size.\n\n"
        "Intuition: imagine standing on a hilly terrain in fog. "
        "You can only feel the slope under your feet. "
        "Take a step downhill. Repeat. Eventually you reach a valley (local minimum).\n\n"
        "Variants: SGD (one sample), mini-batch (subset), Adam (adaptive learning rates).",
    ),
    # RFT / QuantoniumOS specific
    (
        "What is RFT and how does it relate to model compression?",
        "RFT (Recursive Fourier Transform / Ratio Frequency Transform) is a basis-decomposition method "
        "used in QuantoniumOS to compress neural network weight tensors.\n\n"
        "Instead of storing full float32 weight matrices, RFT decomposes them into a sparse set of "
        "frequency-domain coefficients (analogous to DCT/FFT) that can reconstruct the original tensor "
        "within a bounded error.\n\n"
        "During inference, weights are decompressed on-the-fly via inverse transform before the forward pass. "
        "This reduces KV-cache and weight storage, enabling larger effective context on constrained hardware.",
    ),
]


# ---------------------------------------------------------------------------
# Dedup
# ---------------------------------------------------------------------------

def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def dedupe(rows: Iterable[Dict]) -> List[Dict]:
    seen: Set[str] = set()
    out: List[Dict] = []
    for row in rows:
        text = row.get("text", "")
        if not isinstance(text, str) or not text.strip():
            continue
        h = _sha(text)
        if h in seen:
            continue
        seen.add(h)
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# Write JSONL
# ---------------------------------------------------------------------------

def write_jsonl(path: Path, rows: Iterable[Dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.getenv("QUANTONIUM_MODEL_ID", "Qwen/Qwen3-1.7B"))
    ap.add_argument("--out", default="ai/training/datasets/grand_curriculum.jsonl")
    ap.add_argument("--chat_logs", default="logs/chat_*.jsonl")
    ap.add_argument("--max_chat_pairs", type=int, default=2000)
    ap.add_argument("--max_repo_files", type=int, default=1500)
    ap.add_argument("--no_arxiv", action="store_true", help="Skip arXiv fetch (offline mode).")
    ap.add_argument("--arxiv_max", type=int, default=2000)
    ap.add_argument("--arxiv_batch", type=int, default=100)
    ap.add_argument("--arxiv_sleep", type=float, default=3.0)
    ap.add_argument(
        "--arxiv_categories",
        default="cs.AI,cs.LG,cs.CL,stat.ML,math.NA,math.OC,quant-ph,cs.DS,cs.CR,eess.SP,physics.comp-ph",
    )
    ap.add_argument("--no_guardrails", action="store_true")
    ap.add_argument("--guardrails_report", default="ai/training/reports/grand_curriculum_guardrails.json")
    ap.add_argument("--guardrails_max_chars", type=int, default=32_000)
    args = ap.parse_args()

    agentic = os.getenv("QUANTONIUM_AGENT_MODE", "1") == "1"
    system = SYSTEM_PROMPT_AGENT if agentic else SYSTEM_PROMPT_BASE
    rows: List[Dict] = []

    # 1. Chat log pairs
    print("=== 1. Loading chat log pairs ===")
    pairs = load_chat_pairs(
        str(REPO_ROOT / args.chat_logs) if not os.path.isabs(args.chat_logs) else args.chat_logs,
        max_pairs=args.max_chat_pairs,
    )
    for u, a in pairs:
        rows.append({
            "text": _qwen_format(system, u, a),
            "source": "chat_logs",
        })
    print(f"  Chat pairs loaded: {len(pairs)}")

    # 2. Reasoning templates
    print("=== 2. Loading reasoning templates ===")
    for q, a in _REASONING_TEMPLATES:
        rows.append({
            "text": _qwen_format(system, q, a),
            "source": "reasoning_templates",
        })
    print(f"  Reasoning templates: {len(_REASONING_TEMPLATES)}")

    # 3. Repo docs + code
    print("=== 3. Loading repo docs and code ===")
    repo_count = 0
    for text in iter_repo_texts(REPO_ROOT, max_files=args.max_repo_files):
        rows.append({"text": text, "source": "repo"})
        repo_count += 1
    print(f"  Repo files loaded: {repo_count}")

    # 4. arXiv abstracts
    if not args.no_arxiv:
        print("=== 4. Fetching arXiv abstracts ===")
        categories = [c.strip() for c in args.arxiv_categories.split(",") if c.strip()]
        arxiv_rows = fetch_arxiv_rows(
            categories=categories,
            max_records=args.arxiv_max,
            batch_size=args.arxiv_batch,
            sleep_sec=args.arxiv_sleep,
        )
        rows.extend(arxiv_rows)
        print(f"  arXiv rows: {len(arxiv_rows)}")
    else:
        print("=== 4. arXiv skipped (--no_arxiv) ===")

    # Dedup
    before = len(rows)
    rows = dedupe(rows)
    print(f"\nDedup: {before} -> {len(rows)} rows")

    # Guardrails
    if not args.no_guardrails:
        print("=== Applying guardrails ===")
        policy = GuardrailPolicy(
            drop_secrets=True,
            redact_pii=True,
            drop_tool_instructions=False,  # tool-call examples must survive
            max_chars=max(0, int(args.guardrails_max_chars)),
        )
        rows, stats = sanitize_corpus_rows(rows, policy=policy)
        report_path = (REPO_ROOT / args.guardrails_report).resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps({"policy": policy.__dict__, "stats": stats.__dict__}, indent=2),
            encoding="utf-8",
        )
        print(f"  After guardrails: {len(rows)} rows (report: {report_path})")

    out_path = (REPO_ROOT / args.out).resolve()
    n = write_jsonl(out_path, rows)
    print(f"\n=== Grand curriculum written: {n} rows -> {out_path} ===")
    print("\nNext step — run training:")
    print(
        f"  python src/apps/train_local_chat_lora.py \\\n"
        f"    --model {args.model} \\\n"
        f"    --corpus {out_path} \\\n"
        f"    --out ai/training/models/grand_lora \\\n"
        f"    --epochs 3 --max_seq_len 1024 --lora_r 32 --lora_alpha 64\n"
        f"\nOr run the launcher: run_grand_training.bat"
    )


if __name__ == "__main__":
    main()
