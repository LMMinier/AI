#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Luis M. Minier / quantoniumos
"""Prepare the legacy 2025 streaming-compression model set with modern RFTMW."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


LEGACY_STREAMING_RFTMW_MODELS: List[Dict[str, str]] = [
    {
        "key": "gptneo_1_3b",
        "model_id": "EleutherAI/gpt-neo-1.3B",
        "label": "GPT-Neo 1.3B",
        "domain": "general text generation",
        "lineage_commit": "0fae6d3c / 5bc8b633",
        "notes": "Original real streaming-compression path; good baseline donor.",
    },
    {
        "key": "codegen_350m",
        "model_id": "Salesforce/codegen-350M-mono",
        "label": "CodeGen 350M Mono",
        "domain": "python code generation",
        "lineage_commit": "afd0c909 / 5bc8b633",
        "notes": "Code-domain branch from the old streaming compressor lineage.",
    },
    {
        "key": "phi2",
        "model_id": "microsoft/phi-2",
        "label": "Phi-2",
        "domain": "reasoning / general assistant",
        "lineage_commit": "5bc8b633",
        "notes": "Compact reasoning-focused donor in the legacy suite.",
    },
    {
        "key": "gptj_6b",
        "model_id": "EleutherAI/gpt-j-6b",
        "label": "GPT-J 6B",
        "domain": "general text generation",
        "lineage_commit": "5bc8b633",
        "notes": "Larger dense general model from the old downloader list.",
    },
    {
        "key": "pythia_2_8b",
        "model_id": "EleutherAI/pythia-2.8b",
        "label": "Pythia 2.8B",
        "domain": "research / general pretrain donor",
        "lineage_commit": "5bc8b633",
        "notes": "Useful donor model for controlled local fine-tuning experiments.",
    },
]


def safe_name(model_id: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in model_id).strip("_")


def run_cmd(cmd: List[str], *, dry_run: bool) -> None:
    pretty = " ".join(f'"{part}"' if " " in part else part for part in cmd)
    print(f"$ {pretty}")
    if dry_run:
        return
    subprocess.run(cmd, check=True, cwd=str(REPO_ROOT))


def default_enabled_steps(args) -> tuple[bool, bool, bool]:
    requested = any((args.probe_rope, args.kv_bench, args.build_rftmw))
    if not requested:
        return True, True, True
    return bool(args.probe_rope), bool(args.kv_bench), bool(args.build_rftmw)


def build_model_plan(profile: Dict[str, str], args, *, do_probe: bool, do_kv: bool, do_build: bool) -> Dict[str, object]:
    model_id = profile["model_id"]
    safe = safe_name(model_id)
    json_root = Path(args.json_dir) / safe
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

    probe_json = str(json_root / "rope_probe.json")
    if do_probe:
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
                "--json-out",
                probe_json,
            ]
        )

    kv_json = str(json_root / "kv_benchmark.json")
    if do_kv:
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
                "--goal-delta-pct",
                str(args.goal_delta_pct),
                "--json-out",
                kv_json,
            ]
        )

    rftmw_pack = str(Path(args.rftmw_cache_dir) / f"{safe}.rftmwpk")
    if do_build:
        commands.append(
            [
                sys.executable,
                "src/apps/build_rftmw_cache.py",
                "--model",
                model_id,
                "--cache_path",
                rftmw_pack,
                "--hf_home",
                args.hf_home,
                "--local_only",
                "--entropy_threshold",
                str(args.entropy_threshold),
                "--keep_ratio",
                str(args.keep_ratio),
                "--max_rft_error",
                str(args.max_rft_error),
            ]
        )

    train_cmd = [
        sys.executable,
        "src/apps/train_local_chat_lora.py",
        "--model",
        model_id,
        "--out",
        f"ai/training/models/{safe}_lora",
        "--local_only",
    ]

    return {
        "profile": dict(profile),
        "outputs": {
            "probe_json": probe_json if do_probe else "",
            "kv_json": kv_json if do_kv else "",
            "rftmw_pack": rftmw_pack if do_build else "",
        },
        "commands": commands,
        "suggested_train_command": train_cmd,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="List the legacy suite models and exit.")
    ap.add_argument("--hf-home", default="ai/hf_cache", help="HF cache root.")
    ap.add_argument("--skip-cache", action="store_true", help="Skip snapshot download/cache step.")
    ap.add_argument("--probe-rope", action="store_true", help="Run RoPE variant probe for each model.")
    ap.add_argument("--kv-bench", action="store_true", help="Run KV perplexity benchmark for each model.")
    ap.add_argument("--build-rftmw", action="store_true", help="Build an RFTMW weight pack for each model.")
    ap.add_argument("--context", type=int, default=80, help="KV benchmark context length.")
    ap.add_argument("--target", type=int, default=30, help="KV benchmark target length.")
    ap.add_argument("--retain", type=float, nargs="*", default=[0.40], help="KV benchmark retention fractions.")
    ap.add_argument("--n-sample", type=int, default=50, help="RoPE probe sample count.")
    ap.add_argument("--energy", type=float, default=0.90, help="RoPE probe K threshold.")
    ap.add_argument("--goal-delta-pct", type=float, default=-10.0,
                    help="Target RFT Auto delta%% goal for KV benchmark.")
    ap.add_argument("--rftmw-cache-dir", default="ai/cache/rftmw", help="Output directory for RFTMW packs.")
    ap.add_argument("--entropy-threshold", type=float, default=0.40)
    ap.add_argument("--keep-ratio", type=float, default=0.30)
    ap.add_argument("--max-rft-error", type=float, default=0.08)
    ap.add_argument("--json-dir", default="data/model_profiles/legacy_rftmw_suite",
                    help="Directory for suite manifests and benchmark JSON outputs.")
    ap.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    args = ap.parse_args()

    if args.list:
        for profile in LEGACY_STREAMING_RFTMW_MODELS:
            print(
                f"{profile['key']:<16} {profile['model_id']:<36} "
                f"{profile['domain']}  [{profile['lineage_commit']}]"
            )
        return

    do_probe, do_kv, do_build = default_enabled_steps(args)

    suite_payload = {
        "suite": "legacy_streaming_rftmw",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "goal_delta_pct": float(args.goal_delta_pct),
        "hf_home": args.hf_home,
        "steps": {
            "cache": not args.skip_cache,
            "probe_rope": do_probe,
            "kv_bench": do_kv,
            "build_rftmw": do_build,
        },
        "models": [],
    }

    for profile in LEGACY_STREAMING_RFTMW_MODELS:
        plan = build_model_plan(profile, args, do_probe=do_probe, do_kv=do_kv, do_build=do_build)
        suite_payload["models"].append(plan)
        print("")
        print(f"# {profile['label']} :: {profile['domain']}")
        for cmd in plan["commands"]:
            run_cmd(cmd, dry_run=args.dry_run)

    out = REPO_ROOT / args.json_dir / "legacy_streaming_rftmw_suite.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not args.dry_run:
        out.write_text(json.dumps(suite_payload, indent=2), encoding="utf-8")
    print("")
    print(f"Suite manifest: {out}{' (not written; dry-run)' if args.dry_run else ''}")


if __name__ == "__main__":
    main()
