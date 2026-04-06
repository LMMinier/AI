#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Luis M. Minier / quantoniumos
"""Prepare a current open-weight model for local quantoniumos workflows."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.apps.open_model_registry import get_profile, list_profiles, profile_to_dict


def safe_name(model_id: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in model_id).strip("_")


def run_cmd(cmd: List[str], *, dry_run: bool) -> None:
    pretty = " ".join(f'"{part}"' if " " in part else part for part in cmd)
    print(f"$ {pretty}")
    if dry_run:
        return
    subprocess.run(cmd, check=True, cwd=str(REPO_ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="List curated model presets and exit.")
    ap.add_argument("--model", default="qwen3_8b", help="Preset key or raw HF model id.")
    ap.add_argument("--hf-home", default="ai/hf_cache", help="HF cache root.")
    ap.add_argument("--skip-cache", action="store_true", help="Skip snapshot download/cache step.")
    ap.add_argument("--probe-rope", action="store_true", help="Run RoPE variant probe on the cached model.")
    ap.add_argument("--kv-bench", action="store_true", help="Run KV perplexity benchmark on the cached model.")
    ap.add_argument("--build-rftmw", action="store_true", help="Build an RFTMW weight pack after caching.")
    ap.add_argument("--context", type=int, default=80, help="KV benchmark context length.")
    ap.add_argument("--target", type=int, default=30, help="KV benchmark target length.")
    ap.add_argument("--retain", type=float, nargs="*", default=[0.40], help="KV benchmark retention fractions.")
    ap.add_argument("--n-sample", type=int, default=50, help="RoPE probe sample count.")
    ap.add_argument("--energy", type=float, default=0.90, help="RoPE probe K threshold.")
    ap.add_argument("--rftmw-cache-dir", default="ai/cache/rftmw", help="Output directory for RFTMW packs.")
    ap.add_argument("--train-out", default="", help="Optional override for LoRA output path.")
    ap.add_argument("--profile-json", default="", help="Where to write the generated prep profile JSON.")
    ap.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    args = ap.parse_args()

    if args.list:
        for profile in list_profiles():
            readiness = "ready" if profile.repo_ready else "heavy"
            print(
                f"{profile.key:<28} {profile.model_id:<48} {profile.release_date}  "
                f"{profile.params:<18} {readiness}"
            )
        return

    try:
        profile = get_profile(args.model)
        model_id = profile.model_id
        profile_payload = profile_to_dict(profile)
    except KeyError:
        model_id = args.model.strip()
        if not model_id:
            raise SystemExit("--model cannot be empty")
        profile_payload = {
            "key": safe_name(model_id),
            "model_id": model_id,
            "label": model_id,
            "family": "custom",
            "release_date": "unknown",
            "params": "unknown",
            "license": "unknown",
            "source_url": "",
            "model_card_url": "",
            "architecture": "unknown",
            "context_length": "unknown",
            "repo_ready": True,
            "notes": "Uncurated raw model id.",
        }

    safe = safe_name(model_id)
    train_out = args.train_out.strip() or f"ai/training/models/{safe}_lora"
    profile_json = args.profile_json.strip() or f"data/model_profiles/{safe}.json"

    commands: List[List[str]] = []

    if not args.skip_cache:
        commands.append(
            [
                sys.executable,
                "src/apps/cache_local_llm.py",
                "--model",
                model_id,
                "--cache-dir",
                args.hf_home,
                "--snapshot",
            ]
        )

    if args.probe_rope:
        commands.append(
            [
                sys.executable,
                "benchmarks/probe_rope_variants.py",
                "--model",
                model_id,
                "--n-sample",
                str(args.n_sample),
                "--energy",
                str(args.energy),
                "--local-only",
                "--hf-home",
                args.hf_home,
            ]
        )

    if args.kv_bench:
        commands.append(
            [
                sys.executable,
                "benchmarks/kv_cache_perplexity_benchmark.py",
                "--model",
                model_id,
                "--context",
                str(args.context),
                "--target",
                str(args.target),
                "--retain",
                *[str(x) for x in args.retain],
                "--local-only",
                "--hf-home",
                args.hf_home,
            ]
        )

    if args.build_rftmw:
        commands.append(
            [
                sys.executable,
                "src/apps/build_rftmw_cache.py",
                "--model",
                model_id,
                "--cache_dir",
                args.rftmw_cache_dir,
                "--hf_home",
                args.hf_home,
                "--local_only",
            ]
        )

    train_cmd = [
        sys.executable,
        "src/apps/train_local_chat_lora.py",
        "--model",
        model_id,
        "--out",
        train_out,
        "--local_only",
    ]

    for cmd in commands:
        run_cmd(cmd, dry_run=args.dry_run)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "profile": profile_payload,
        "hf_home": args.hf_home,
        "commands_run": commands,
        "suggested_train_command": train_cmd,
        "notes": [
            "Use local-only flags after the cache step so all later stages stay offline.",
            "For larger models, LoRA training may still require quantization or more VRAM/RAM than this repo assumes.",
        ],
    }

    out = REPO_ROOT / profile_json
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
    except PermissionError:
        out = REPO_ROOT / "data" / "model_profiles" / f"{safe}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
    if not args.dry_run:
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("")
    print(f"Prep profile: {out}{' (not written; dry-run)' if args.dry_run else ''}")
    print("Suggested LoRA command:")
    print(" ".join(f'"{part}"' if " " in part else part for part in train_cmd))


if __name__ == "__main__":
    main()
