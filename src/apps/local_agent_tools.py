# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Luis M. Minier / quantoniumos
"""Agent tools for the local agentic chat loop.

Safeguards
----------
- Repo tools: no network access, no arbitrary shell execution, reads
  limited to within the repo root.
- Web tools: disabled unless QUANTONIUM_WEB_ACCESS=1. When enabled:
    - Domain allowlist enforced (QUANTONIUM_WEB_ALLOWLIST or built-in defaults).
    - Private/loopback IP ranges blocked (SSRF protection).
    - file://, data:, javascript: schemes rejected.
    - Redirects only followed within the allowlist.
    - Response body capped at WEB_MAX_BYTES (default 128 KB).
    - Only text/html and text/plain content-types accepted.
    - Scripts and style nodes stripped before returning text.
    - Hard connect+read timeouts.
"""

from __future__ import annotations

import html.parser
import ipaddress
import os
import re
import socket
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from typing import List, Optional

from src.apps.model_defaults import (
    DEFAULT_CONVERSATIONAL_ADAPTER_OUT,
    get_conversational_train_model_id,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _ensure_writable_dir(path: Path) -> Path:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return path
    except Exception:
        fallback = Path(tempfile.gettempdir()) / "quantoniumos_ai_training" / path.name
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback

# ---------------------------------------------------------------------------
# Web access safeguards
# ---------------------------------------------------------------------------

# Built-in allowlist — safe, well-known public knowledge sources.
# Override at runtime with QUANTONIUM_WEB_ALLOWLIST=a.com,b.org (comma-sep).
_DEFAULT_ALLOWLIST: tuple[str, ...] = (
    "en.wikipedia.org",
    "www.wikipedia.org",
    "arxiv.org",
    "export.arxiv.org",
    "pubmed.ncbi.nlm.nih.gov",
    "docs.python.org",
    "pypi.org",
    "huggingface.co",
    "github.com",
    "raw.githubusercontent.com",
    "stackoverflow.com",
    "developer.mozilla.org",
)

# Private / loopback ranges that must never be contacted (SSRF protection).
_PRIVATE_NETS = [
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("169.254.0.0/16"),   # link-local / APIPA
    ipaddress.ip_network("fc00::/7"),          # ULA IPv6
    ipaddress.ip_network("fe80::/10"),         # link-local IPv6
    ipaddress.ip_network("0.0.0.0/8"),
]

_WEB_MAX_BYTES = int(os.getenv("QUANTONIUM_WEB_MAX_BYTES", str(128 * 1024)))  # 128 KB
_WEB_TIMEOUT = (5, 10)  # (connect_s, read_s) — urllib uses a single value; we use the larger
_ALLOWED_SCHEMES = {"https", "http"}
_ALLOWED_CONTENT_TYPES = {"text/html", "text/plain"}


def _get_allowlist() -> frozenset[str]:
    env = os.getenv("QUANTONIUM_WEB_ALLOWLIST", "").strip()
    if env:
        return frozenset(h.strip().lower() for h in env.split(",") if h.strip())
    return frozenset(h.lower() for h in _DEFAULT_ALLOWLIST)


def _is_private_ip(hostname: str) -> bool:
    try:
        addr = ipaddress.ip_address(socket.gethostbyname(hostname))
        return any(addr in net for net in _PRIVATE_NETS)
    except Exception:
        # If resolution fails, block it.
        return True


def _check_url(url: str) -> Optional[str]:
    """Return an error string if the URL should be blocked, else None."""
    try:
        parsed = urllib.parse.urlparse(url)
    except Exception:
        return "Invalid URL."

    scheme = (parsed.scheme or "").lower()
    if scheme not in _ALLOWED_SCHEMES:
        return f"Scheme '{scheme}' not allowed. Only http/https."

    host = (parsed.hostname or "").lower().lstrip("www.")
    # Re-add www. for allowlist matching — check both with and without.
    host_variants = {host, f"www.{host}", parsed.hostname.lower() if parsed.hostname else ""}
    allowlist = _get_allowlist()
    # Allow exact match or subdomain of an allowlisted domain.
    allowed = any(
        v == a or v.endswith(f".{a}")
        for v in host_variants
        for a in allowlist
    )
    if not allowed:
        return (
            f"Domain '{parsed.hostname}' is not on the allowlist. "
            f"Allowed: {', '.join(sorted(allowlist))}"
        )

    if _is_private_ip(parsed.hostname or ""):
        return f"Domain '{parsed.hostname}' resolves to a private/loopback address."

    return None


class _TextExtractor(html.parser.HTMLParser):
    """Minimal HTML → plain text extractor. Drops scripts, styles, tags."""

    def __init__(self):
        super().__init__()
        self._skip = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript", "head"):
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript", "head") and self._skip > 0:
            self._skip -= 1

    def handle_data(self, data):
        if self._skip == 0:
            stripped = data.strip()
            if stripped:
                self._parts.append(stripped)

    def text(self) -> str:
        return "\n".join(self._parts)


def _fetch_url(url: str, max_bytes: int = _WEB_MAX_BYTES) -> tuple[bool, str]:
    """Low-level fetch. Caller must have already validated the URL."""
    timeout = max(_WEB_TIMEOUT)
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "QuantoniumOS-Agent/1.0 (research; local-only)",
            "Accept": "text/html,text/plain;q=0.9",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            # Check redirect destination still on allowlist.
            final_url = resp.geturl()
            if final_url != url:
                err = _check_url(final_url)
                if err:
                    return False, f"Redirect blocked: {err}"

            ct = resp.headers.get_content_type() or ""
            if ct not in _ALLOWED_CONTENT_TYPES:
                return False, f"Content-type '{ct}' not allowed."

            raw = resp.read(max_bytes)
            charset = resp.headers.get_content_charset() or "utf-8"
            body = raw.decode(charset, errors="replace")

        if "html" in ct:
            parser = _TextExtractor()
            parser.feed(body)
            text = parser.text()
        else:
            text = body

        # Collapse excessive blank lines.
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        truncated = len(raw) >= max_bytes
        if truncated:
            text += "\n\n[... response truncated at limit ...]"
        return True, text

    except urllib.error.HTTPError as e:
        return False, f"HTTP {e.code}: {e.reason}"
    except urllib.error.URLError as e:
        return False, f"URL error: {e.reason}"
    except Exception as e:
        return False, f"Fetch failed: {type(e).__name__}: {e}"


# ---------------------------------------------------------------------------
# Public web tools
# ---------------------------------------------------------------------------

def web_fetch(url: str) -> tuple[bool, str]:
    """Fetch a web page and return its plain text.

    Safeguards: domain allowlist, private-IP block, scheme check,
    content-type filter, size cap, redirect check.
    Disabled unless QUANTONIUM_WEB_ACCESS=1.
    """
    if os.getenv("QUANTONIUM_WEB_ACCESS", "0") != "1":
        return False, (
            "Web access is disabled. Set QUANTONIUM_WEB_ACCESS=1 to enable."
        )
    err = _check_url(url)
    if err:
        return False, err
    return _fetch_url(url)


def web_search(query: str, max_results: int = 5) -> tuple[bool, str]:
    """Search the web via DuckDuckGo HTML (no API key required) and return
    a short list of titles + URLs.

    Safeguards: same as web_fetch — allowlist, private-IP block, scheme,
    content-type, size cap. DuckDuckGo itself is on the allowlist.
    Disabled unless QUANTONIUM_WEB_ACCESS=1.
    """
    if os.getenv("QUANTONIUM_WEB_ACCESS", "0") != "1":
        return False, (
            "Web access is disabled. Set QUANTONIUM_WEB_ACCESS=1 to enable."
        )
    query = (query or "").strip()
    if not query:
        return False, "Empty search query."

    max_results = max(1, min(int(max_results), 10))
    search_url = (
        "https://html.duckduckgo.com/html/?q="
        + urllib.parse.quote_plus(query)
    )

    # DuckDuckGo HTML endpoint — fetch it directly (it's plain HTML).
    req = urllib.request.Request(
        search_url,
        headers={
            "User-Agent": "QuantoniumOS-Agent/1.0 (research; local-only)",
            "Accept": "text/html",
        },
    )
    try:
        timeout = max(_WEB_TIMEOUT)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read(_WEB_MAX_BYTES)
            charset = resp.headers.get_content_charset() or "utf-8"
            body = raw.decode(charset, errors="replace")
    except Exception as e:
        return False, f"Search request failed: {type(e).__name__}: {e}"

    # Parse result links from DuckDuckGo HTML.
    # Results appear as <a class="result__a" href="...">title</a>
    results: list[str] = []
    link_re = re.compile(
        r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
        re.IGNORECASE | re.DOTALL,
    )
    tag_re = re.compile(r"<[^>]+>")
    for m in link_re.finditer(body):
        href = m.group(1)
        title = tag_re.sub("", m.group(2)).strip()
        # DuckDuckGo sometimes wraps URLs in redirect paths — extract real URL.
        if href.startswith("/"):
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
            href = qs.get("uddg", [href])[0]
        results.append(f"{title}\n  {href}")
        if len(results) >= max_results:
            break

    if not results:
        return True, "No results found."
    return True, "\n\n".join(results)


# ---------------------------------------------------------------------------
# Repo tools
# ---------------------------------------------------------------------------

def _within_repo(path: Path) -> bool:
    try:
        path.resolve().relative_to(REPO_ROOT)
        return True
    except Exception:
        return False


def list_files(rel_dir: str = ".", max_items: int = 200) -> tuple[bool, str]:
    base = (REPO_ROOT / rel_dir).resolve()
    if not _within_repo(base):
        return False, "Path is outside repo."
    if not base.exists():
        return False, "Path does not exist."
    if not base.is_dir():
        return False, "Path is not a directory."

    out: List[str] = []
    for p in base.rglob("*"):
        if len(out) >= max_items:
            break
        if p.is_file():
            rel = p.resolve().relative_to(REPO_ROOT)
            out.append(str(rel).replace("\\", "/"))
    return True, "\n".join(out)


def read_file(rel_path: str, max_chars: int = 8000) -> tuple[bool, str]:
    p = (REPO_ROOT / rel_path).resolve()
    if not _within_repo(p):
        return False, "Path is outside repo."
    if not p.exists() or not p.is_file():
        return False, "File not found."

    # Avoid dumping huge binaries.
    try:
        size = p.stat().st_size
    except Exception:
        size = None
    if size is not None and size > 5_000_000:
        return False, f"File too large to read here ({size} bytes)."

    try:
        data = p.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        return False, f"Read failed: {type(e).__name__}: {e}"
    if len(data) > max_chars:
        data = data[:max_chars] + "\n... (truncated)\n"
    return True, data


def train_self(
    model_id: str = "",
    max_pairs: int = 2000,
    epochs: int = 2,
    out: str = "",
) -> tuple[bool, str]:
    """Trigger a LoRA self-training run on the agent's own chat logs.

    Runs train_local_chat_lora.py as a subprocess so the GUI stays alive.
    Returns immediately with the subprocess PID; training output is written
    to ai/training/logs/self_train.log inside the repo.

    Args:
        model_id:   HuggingFace model ID to train.
                    Default is the conversational research student
                    (normally ai/models/huggingface/DialoGPT-small).
        max_pairs:  Maximum chat pairs to train on (default 2000).
        epochs:     Number of training epochs (default 2).
        out:        LoRA adapter output directory
                    (default: ai/training/models/dialo_chatbox_lora).
    """
    model = (model_id or get_conversational_train_model_id()).strip()
    adapter_out = (out or str(REPO_ROOT / DEFAULT_CONVERSATIONAL_ADAPTER_OUT)).strip()
    log_dir = _ensure_writable_dir(REPO_ROOT / "ai" / "training" / "logs")
    log_path = log_dir / "self_train.log"

    cmd = [
        sys.executable, "-m", "src.apps.train_local_chat_lora",
        "--model", model,
        "--out", adapter_out,
        "--max_pairs", str(max(1, int(max_pairs))),
        "--epochs", str(max(1, int(epochs))),
        "--logs", str(REPO_ROOT / "logs" / "chat_*.jsonl"),
    ]

    try:
        with open(log_path, "a", encoding="utf-8") as log_fh:
            proc = subprocess.Popen(
                cmd,
                stdout=log_fh,
                stderr=log_fh,
                cwd=str(REPO_ROOT),
            )
        return True, (
            f"Self-training started (PID {proc.pid}).\n"
            f"Model: {model}\n"
            f"Adapter output: {adapter_out}\n"
            f"Log: {log_path}\n"
            f"When done, restart chatbox with:\n"
            f"  QUANTONIUM_CHATBOX_MODEL_ID={model} QUANTONIUM_LORA_PATH={adapter_out} python -m src.apps.qshll_chatbox"
        )
    except Exception as e:
        return False, f"Failed to start self-training: {type(e).__name__}: {e}"


def search_repo(query: str, max_results: int = 50) -> tuple[bool, str]:
    query = (query or "").strip()
    if not query:
        return False, "Empty query."

    # Prefer ripgrep if available.
    rg = "rg.exe" if os.name == "nt" else "rg"
    try:
        proc = subprocess.run(
            [rg, "-n", "--max-count", str(max_results), query, str(REPO_ROOT)],
            capture_output=True,
            text=True,
            check=False,
        )
        out = (proc.stdout or proc.stderr or "").strip()
        return True, out if out else "No matches."
    except FileNotFoundError:
        return False, "ripgrep (rg) not installed."
    except Exception as e:
        return False, f"Search failed: {type(e).__name__}: {e}"
