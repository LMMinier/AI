# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025 Luis M. Minier / quantoniumos
"""Train a small LoRA adapter on your local chat transcripts.

This is the simplest practical way to make the local model "smarter" for *your* domain
without retraining a full LLM.

Input
- Chatbox JSONL logs written by src/apps/qshll_chatbox.py in ./logs/chat_*.jsonl

Output
- A LoRA adapter directory (default: ai/training/models/local_chat_lora)

Usage
- python src/apps/train_local_chat_lora.py --model ai/models/huggingface/Salesforce_codegen-350M-mono --out ai/training/models/local_chat_lora

After training, run chatbox with:
- QUANTONIUM_LORA_PATH=ai/training/models/local_chat_lora QUANTONIUM_MODEL_ID=ai/models/huggingface/Salesforce_codegen-350M-mono python src/apps/qshll_chatbox.py

Notes
- Training is local and can be slow on CPU.
- Keep prompts non-agentic; this script does not add tool use.
- Best results come from curated project data: repo docs, architecture walkthroughs,
  benchmark/debug explanations, theorem notes, preferred response style, and
  code reasoning examples from this codebase.
- Avoid low-signal junk chats or noisy logs.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.apps.ai_model_wrapper import inspect_local_model_compatibility
from src.apps.model_defaults import DEFAULT_CHATBOX_MODEL_ID
from src.apps.transformers_runtime import (
    build_model_load_kwargs,
    prepare_text_generation_runtime,
    torch_import_healthcheck,
)
from src.apps.training_guardrails import (
    GuardrailPolicy,
    GuardrailStats,
    sanitize_corpus_jsonl,
    sanitize_text,
)


def load_chat_pairs(log_glob: str, max_pairs: int = 2000) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    for path in sorted(glob.glob(log_glob)):
        last_user = None
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                t = obj.get("type")
                if t == "user":
                    last_user = obj.get("text", "")
                elif t == "assistant" and last_user is not None:
                    pairs.append((last_user, obj.get("text", "")))
                    last_user = None
                if len(pairs) >= max_pairs:
                    return pairs
    return pairs


def load_corpus_texts(corpus_path: str) -> List[str]:
    texts: List[str] = []
    with open(corpus_path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = row.get("text")
            if isinstance(text, str) and text.strip():
                texts.append(text)
    return texts


def format_example(user_text: str, assistant_text: str, tokenizer=None) -> str:
    model_id = os.getenv("QUANTONIUM_MODEL_ID", "")
    mid = (model_id or "").lower()
    agentic = os.getenv("QUANTONIUM_AGENT_MODE", "0") == "1"
    if agentic:
        web_note = (
            " web_search (query the web via DuckDuckGo), web_fetch (retrieve a page by URL),"
            if os.getenv("QUANTONIUM_WEB_ACCESS", "0") == "1"
            else ""
        )
        system_prompt = (
            "You are a helpful local AI agent for the QuantoniumOS repository. "
            f"You can use tools: search_repo, read_file, list_files, train_self,{web_note} "
            "by responding with a JSON object: "
            '{"tool":"<name>","args":{...}}. '
            "Web access is limited to an approved domain allowlist. "
            "Never access private IPs, localhost, or file:// URLs. "
            "Refuse arbitrary system commands outside the repo. "
            "When asked to improve yourself, use train_self to schedule a LoRA training run."
        )
    else:
        system_prompt = (
            "You are a helpful, non-agentic assistant. "
            "Refuse downloads, external network access, and system modification commands."
        )
    if tokenizer is not None and getattr(tokenizer, "chat_template", None):
        try:
            rendered = tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_text.strip()},
                    {"role": "assistant", "content": assistant_text.strip()},
                ],
                tokenize=False,
                add_generation_prompt=False,
            )
            if isinstance(rendered, str) and rendered.strip():
                return rendered
        except Exception:
            pass
    if "tinyllama" in mid and "chat" in mid:
        # Provide a full supervised ChatML turn (prompt + target answer).
        return "\n".join(
            [
                f"<|system|>\n{system_prompt}</s>",
                f"<|user|>\n{user_text.strip()}</s>",
                f"<|assistant|>\n{assistant_text.strip()}</s>",
            ]
        )
    if any(tag in mid for tag in ("qwen", "phi")) and any(tag in mid for tag in ("chat", "instruct", "reasoning")):
        return "\n".join(
            [
                f"<|system|>\n{system_prompt}</s>",
                f"<|user|>\n{user_text.strip()}</s>",
                f"<|assistant|>\n{assistant_text.strip()}</s>",
            ]
        )
    # Plain supervised pair.
    return "\n".join(
        [
            f"System: {system_prompt}",
            f"User: {user_text.strip()}",
            f"Assistant: {assistant_text.strip()}",
        ]
    )


TORCH_AVAILABLE: Optional[bool] = None


def _torch_import_healthcheck(timeout_s: Optional[float] = None) -> tuple[bool, str]:
    return torch_import_healthcheck(timeout_s=timeout_s)


def _lazy_import_training_stack():
    global TORCH_AVAILABLE
    if TORCH_AVAILABLE is True:
        import torch  # noqa: PLC0415
        from datasets import Dataset  # noqa: PLC0415
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415
        from peft import LoraConfig, get_peft_model  # noqa: PLC0415
        from trl import SFTTrainer, SFTConfig  # noqa: PLC0415

        return torch, Dataset, AutoModelForCausalLM, AutoTokenizer, LoraConfig, get_peft_model, SFTTrainer, SFTConfig

    ok, detail = _torch_import_healthcheck()
    if not ok:
        TORCH_AVAILABLE = False
        raise SystemExit(
            "PyTorch healthcheck failed. "
            f"Details: {detail}"
        )

    prepare_text_generation_runtime()
    import torch  # noqa: PLC0415
    from datasets import Dataset  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415
    from peft import LoraConfig, get_peft_model  # noqa: PLC0415
    from trl import SFTTrainer, SFTConfig  # noqa: PLC0415

    TORCH_AVAILABLE = True
    return torch, Dataset, AutoModelForCausalLM, AutoTokenizer, LoraConfig, get_peft_model, SFTTrainer, SFTConfig


def _pick_training_device(torch_module):
    forced = os.getenv("QUANTONIUM_TRAIN_DEVICE", "").strip().lower()
    if forced:
        return torch_module.device(forced)
    if torch_module.cuda.is_available():
        return torch_module.device("cuda")
    if getattr(torch_module.backends, "mps", None) is not None and torch_module.backends.mps.is_available():
        return torch_module.device("mps")
    return torch_module.device("cpu")


def _bf16_supported(torch_module) -> bool:
    if not torch_module.cuda.is_available():
        return False
    try:
        return bool(getattr(torch_module.cuda, "is_bf16_supported", lambda: False)())
    except Exception:
        return False


def resolve_target_modules(model, mode: str) -> List[str]:
    """Pick LoRA target modules that match the loaded architecture."""
    if mode != "auto":
        return [m.strip() for m in mode.split(",") if m.strip()]

    module_names = [name for name, _ in model.named_modules()]

    # LLaMA/TinyLlama family.
    if any(name.endswith("q_proj") for name in module_names):
        return [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]

    # Phi / hybrid attention families.
    if any(name.endswith("Wqkv") for name in module_names):
        return ["Wqkv", "out_proj", "fc1", "fc2"]
    if any(name.endswith("qkv_proj") for name in module_names):
        return ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"]
    if any(name.endswith("gate_up_proj") for name in module_names):
        return ["q_proj", "k_proj", "v_proj", "o_proj", "gate_up_proj", "down_proj"]

    # GPT-2/DialoGPT family.
    if any(name.endswith("c_attn") for name in module_names):
        return ["c_attn", "c_proj"]

    # Falcon family.
    if any(name.endswith("query_key_value") for name in module_names):
        return ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"]

    # Conservative fallback.
    proj_like = sorted({
        name.split(".")[-1]
        for name in module_names
        if name.split(".")[-1].endswith("proj")
    })
    if proj_like:
        return proj_like
    return ["c_attn", "c_proj"]


def count_parameters(model) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def _write_optional_json_report(path: str, payload: Dict[str, object], *, label: str) -> None:
    target = Path(path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved {label}: {target}")
    except OSError as exc:
        print(f"Warning: could not write {label} to {target}: {exc}")


def run_rft_prestage(
    model,
    *,
    layer_limit: Optional[int],
    entropy_threshold: float,
    keep_ratio: float,
    max_rft_error: float,
    report_path: str,
) -> None:
    """Compress base weights with RFTMW and persist a report for reproducibility."""
    from quantonium_os_src.engine.rftmw_memory import RFTMWMemoryLayer

    mem = RFTMWMemoryLayer(
        entropy_threshold=entropy_threshold,
        weight_keep_ratio=keep_ratio,
        max_rft_error=max_rft_error,
    )
    report = mem.ingest_model(model, layer_limit=layer_limit, verbose=True)
    rows = mem.layer_report()

    payload = {
        "entropy_threshold": entropy_threshold,
        "weight_keep_ratio": keep_ratio,
        "max_rft_error": max_rft_error,
        "layer_limit": layer_limit,
        "summary": {
            "total_original_bytes": report.total_original_bytes,
            "total_compressed_bytes": report.total_compressed_bytes,
            "rft_layers": report.rft_layers,
            "int8_layers": report.int8_layers,
            "skip_layers": report.skip_layers,
            "compression_ratio": (
                report.total_original_bytes / max(report.total_compressed_bytes, 1)
            ),
        },
        "layers": rows,
    }

    out = Path(report_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved RFT pre-stage report: {out}")


def _apply_rftmw_quantized_base(
    model,
    *,
    layer_limit: Optional[int],
    entropy_threshold: float,
    keep_ratio: float,
    max_rft_error: float,
) -> Dict[str, object]:
    torch, *_rest = _lazy_import_training_stack()
    from quantonium_os_src.engine.rftmw_memory import RFTMWMemoryLayer

    mem = RFTMWMemoryLayer(
        entropy_threshold=entropy_threshold,
        weight_keep_ratio=keep_ratio,
        max_rft_error=max_rft_error,
    )
    mem.ingest_model(model, layer_limit=layer_limit, verbose=True)
    names = set(mem.weight_names())
    applied = 0
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name not in names:
                continue
            arr = mem.get_weight(name)
            t = torch.from_numpy(arr).to(device=param.device, dtype=param.dtype)
            param.copy_(t.reshape(param.shape))
            applied += 1
    return {"applied_layers": applied, "layer_limit": layer_limit}


def _guardrails_filter_texts(texts: List[str], policy: GuardrailPolicy) -> Tuple[List[str], GuardrailStats]:
    stats = GuardrailStats()
    out: List[str] = []
    for t in texts:
        stats.rows_in += 1
        cleaned = sanitize_text(t, policy, stats)
        if cleaned is None:
            continue
        out.append(cleaned)
        stats.rows_out += 1
    return out, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model",
        default=os.getenv("QUANTONIUM_MODEL_ID", DEFAULT_CHATBOX_MODEL_ID),
    )
    ap.add_argument("--logs", default="logs/chat_*.jsonl")
    ap.add_argument("--corpus", default=None, help="Path to a JSONL corpus with {'text': ...} rows")
    ap.add_argument("--out", default="ai/training/models/local_chat_lora")
    ap.add_argument("--max_pairs", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max_steps", type=int, default=-1, help="If >0, override epochs with a fixed number of optimizer steps.")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--max_seq_len", type=int, default=512)
    ap.add_argument("--local_only", action="store_true", help="Load model/tokenizer from local HF cache only.")
    ap.add_argument(
        "--target_modules",
        default="auto",
        help="LoRA target modules. Use 'auto' or comma-separated names (e.g., q_proj,v_proj,o_proj).",
    )
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--warmup_ratio", type=float, default=0.03)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--lr_scheduler", default="cosine")
    ap.add_argument(
        "--rft_prestage",
        action="store_true",
        help="Run RFTMW compression on frozen base weights before LoRA training and save a report.",
    )
    ap.add_argument(
        "--rft_layer_limit",
        type=int,
        default=24,
        help="Max number of parameter tensors to RFT-compress in pre-stage (keeps runtime practical).",
    )
    ap.add_argument("--rft_entropy_threshold", type=float, default=0.40)
    ap.add_argument("--rft_keep_ratio", type=float, default=0.30)
    ap.add_argument("--rft_max_error", type=float, default=0.08)
    ap.add_argument(
        "--rft_report",
        default="ai/training/reports/rft_prestage.json",
        help="Where to write RFT pre-stage compression report JSON.",
    )
    ap.add_argument(
        "--train_report",
        default="ai/training/reports/trainability.json",
        help="Where to write parameter/trainability summary JSON.",
    )
    ap.add_argument(
        "--no_guardrails",
        action="store_true",
        help="Disable training guardrails (not recommended).",
    )
    ap.add_argument("--guardrails_report", default="ai/training/reports/guardrails.json")
    ap.add_argument("--guardrails_max_chars", type=int, default=32_000)
    ap.add_argument(
        "--rftmw_quantize_base",
        action="store_true",
        help="Apply RFTMW compression+decompression to base weights before LoRA training (trains in the same lossy space as RFTMW inference).",
    )
    ap.add_argument(
        "--float16",
        action="store_true",
        default=True,
        help="Load model in float16 to halve RAM usage on CPU (default: True). Use --no_float16 to disable.",
    )
    ap.add_argument("--no_float16", dest="float16", action="store_false")
    args = ap.parse_args()

    # Force float16 loading to halve RAM: 3.4GB -> 1.7GB for Qwen3-1.7B on CPU.
    if args.float16:
        os.environ["QUANTONIUM_LOCAL_LOAD_DTYPE"] = "float16"

    # Ensure prompt formatting matches the model being trained.
    os.environ["QUANTONIUM_MODEL_ID"] = args.model

    torch, Dataset, AutoModelForCausalLM, AutoTokenizer, LoraConfig, get_peft_model, SFTTrainer, SFTConfig = _lazy_import_training_stack()
    compat = inspect_local_model_compatibility(args.model, local_only=args.local_only)
    if not compat.supported:
        raise SystemExit(compat.reason)
    load_target = compat.resolved_path or args.model

    if args.local_only:
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")

    train_device = _pick_training_device(torch)
    use_cuda = train_device.type == "cuda"
    use_bf16 = _bf16_supported(torch)

    tokenizer = AutoTokenizer.from_pretrained(load_target, local_files_only=args.local_only)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.corpus:
        # Train on a multi-domain corpus (plain causal LM text)
        if not os.path.exists(args.corpus):
            raise SystemExit(f"Corpus not found: {args.corpus}")
        corpus_path = args.corpus
        if not args.no_guardrails:
            policy = GuardrailPolicy(
                drop_secrets=True,
                redact_pii=True,
                drop_tool_instructions=True,
                max_chars=max(0, int(args.guardrails_max_chars)),
            )
            src = Path(args.corpus)
            sanitized = Path("ai/training/datasets/_sanitized") / src.name
            report = Path(args.guardrails_report)
            corpus_report = report.with_name(report.stem + "_corpus.json")
            sanitize_corpus_jsonl(
                str(src),
                str(sanitized),
                policy=policy,
                report_path=str(corpus_report),
            )
            corpus_path = str(sanitized)
            print(f"Sanitized corpus -> {corpus_path} (report: {corpus_report})")

        texts = load_corpus_texts(corpus_path)
        if not texts:
            raise SystemExit("Corpus JSONL must contain at least one non-empty 'text' row")
        ds = Dataset.from_dict({"text": texts})
        print(f"Loaded corpus: {corpus_path} rows={len(ds)}")
    else:
        # Train on your chat logs as instruction-style pairs
        pairs = load_chat_pairs(args.logs, max_pairs=args.max_pairs)
        if not pairs:
            raise SystemExit(f"No training pairs found in {args.logs}. Chat a bit first to create logs/chat_*.jsonl")
        texts = [format_example(u, a, tokenizer=tokenizer) for (u, a) in pairs]
        if args.no_guardrails:
            ds = Dataset.from_dict({"text": texts})
            print(f"Loaded chat pairs: {len(texts)}")
        else:
            policy = GuardrailPolicy(
                drop_secrets=True,
                redact_pii=True,
                drop_tool_instructions=True,
                max_chars=max(0, int(args.guardrails_max_chars)),
            )
            cleaned, stats = _guardrails_filter_texts(texts, policy)
            ds = Dataset.from_dict({"text": cleaned})
            print(f"Loaded chat pairs: {len(cleaned)} (from {len(texts)}; dropped={len(texts)-len(cleaned)})")
            _write_optional_json_report(
                args.guardrails_report,
                {
                    "policy": {
                        "drop_secrets": policy.drop_secrets,
                        "redact_pii": policy.redact_pii,
                        "drop_tool_instructions": policy.drop_tool_instructions,
                        "max_chars": policy.max_chars,
                    },
                    "stats": {
                        "rows_in": stats.rows_in,
                        "rows_out": stats.rows_out,
                        "dropped_secrets": stats.dropped_secrets,
                        "dropped_tool_instructions": stats.dropped_tool_instructions,
                        "truncated": stats.truncated,
                        "redacted_emails": stats.redacted_emails,
                        "redacted_phones": stats.redacted_phones,
                        "redacted_ssn": stats.redacted_ssn,
                        "redacted_private_keys": stats.redacted_private_keys,
                    },
                },
                label="guardrails report",
            )

    model = AutoModelForCausalLM.from_pretrained(
        load_target,
        **build_model_load_kwargs(torch, train_device, local_files_only=args.local_only),
    )
    model.config.use_cache = False
    try:
        if use_cuda and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        elif hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
    except Exception:
        pass

    if args.rftmw_quantize_base:
        info = _apply_rftmw_quantized_base(
            model,
            layer_limit=args.rft_layer_limit,
            entropy_threshold=args.rft_entropy_threshold,
            keep_ratio=args.rft_keep_ratio,
            max_rft_error=args.rft_max_error,
        )
        print(f"Applied RFTMW-quantized base weights: {info}")

    if args.rft_prestage:
        run_rft_prestage(
            model,
            layer_limit=args.rft_layer_limit,
            entropy_threshold=args.rft_entropy_threshold,
            keep_ratio=args.rft_keep_ratio,
            max_rft_error=args.rft_max_error,
            report_path=args.rft_report,
        )

    target_modules = resolve_target_modules(model, args.target_modules)
    print(f"LoRA target modules: {target_modules}")

    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )

    model = get_peft_model(model, lora)
    total_params, trainable_params = count_parameters(model)
    pct = 100.0 * trainable_params / max(total_params, 1)
    print(f"Model parameters: total={total_params:,} trainable={trainable_params:,} ({pct:.3f}%)")

    _write_optional_json_report(
        args.train_report,
        {
            "model": args.model,
            "load_target": load_target,
            "target_modules": target_modules,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "trainable_percent": pct,
            "dataset_rows": len(ds),
            "max_seq_len": args.max_seq_len,
            "epochs": args.epochs,
            "max_steps": args.max_steps,
            "batch": args.batch,
            "grad_accum": args.grad_accum,
            "learning_rate": args.lr,
            "warmup_ratio": args.warmup_ratio,
            "weight_decay": args.weight_decay,
            "lr_scheduler": args.lr_scheduler,
            "device": str(train_device),
            "bf16": use_bf16,
            "local_only": args.local_only,
        },
        label="trainability report",
    )

    training_args = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        logging_steps=10,
        save_steps=100,
        save_total_limit=2,
        use_cpu=(train_device.type == "cpu"),
        optim="adamw_torch",
        # On CPU with float16 weights: enable fp16 training so the optimizer
        # keeps fp16 master weights instead of upcasting to fp32 (saves ~800MB).
        fp16=(use_cuda and not use_bf16) or (train_device.type == "cpu" and args.float16),
        bf16=use_bf16,
        gradient_checkpointing=use_cuda,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        lr_scheduler_type=args.lr_scheduler,
        report_to=[],
        dataset_text_field="text",
        max_length=args.max_seq_len,
        packing=False,
        padding_free=False,
        use_cache=False,
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=ds,
        args=training_args,
    )

    trainer.train()

    os.makedirs(args.out, exist_ok=True)
    trainer.model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)

    print(f"Saved LoRA adapter to: {args.out}")


if __name__ == "__main__":
    main()
