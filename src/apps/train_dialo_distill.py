# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Luis M. Minier / quantoniumos
"""Distill a smarter DialoGPT-small adapter from a stronger local teacher.

This script does response distillation, not full logit-level KD:

1. Load prompts from a local corpus and optional chat logs.
2. Ask a stronger local teacher model to answer those prompts.
3. Convert the teacher answers into a supervised corpus for DialoGPT-small.
4. Launch the existing LoRA trainer on the distilled corpus.

The goal is practical: make DialoGPT-small sharper as the research/runtime proof
model without changing the live chatbox default.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.apps.ai_model_wrapper import inspect_local_model_compatibility
from src.apps.model_defaults import (
    DEFAULT_CODEGEN_MODEL_ID,
    DEFAULT_DISTILLATION_ADAPTER_OUT,
    DEFAULT_DISTILLATION_CORPUS_OUT,
    DEFAULT_DISTILLATION_LOG_GLOB,
    DEFAULT_DISTILLATION_PROMPT_CORPUS,
    DEFAULT_DISTILLATION_TEACHER_CANDIDATES,
    get_distillation_student_model_id,
)
from src.apps.train_local_chat_lora import format_example, load_chat_pairs
from src.apps.transformers_runtime import (
    build_model_load_kwargs,
    prepare_generation_batch,
    prepare_text_generation_runtime,
    torch_import_healthcheck,
)

_USER_PATTERNS = (
    re.compile(r"<\|im_start\|>user\s*(.*?)<\|im_end\|>", re.IGNORECASE | re.DOTALL),
    re.compile(r"<\|user\|>\s*(.*?)</s>", re.IGNORECASE | re.DOTALL),
    re.compile(r"User:\s*(.*?)\nAssistant:", re.IGNORECASE | re.DOTALL),
)


def _lazy_import_generation_stack():
    ok, detail = torch_import_healthcheck()
    if not ok:
        raise SystemExit(f"PyTorch healthcheck failed: {detail}")
    prepare_text_generation_runtime()
    import torch  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    return torch, AutoModelForCausalLM, AutoTokenizer


def _pick_device(torch_module):
    forced = os.getenv("QUANTONIUM_DISTILL_DEVICE", "").strip().lower()
    if forced:
        return torch_module.device(forced)
    if torch_module.cuda.is_available():
        return torch_module.device("cuda")
    if getattr(torch_module.backends, "mps", None) is not None and torch_module.backends.mps.is_available():
        return torch_module.device("mps")
    return torch_module.device("cpu")


def _clean_text(text: str) -> str:
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _resolved_output_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return (REPO_ROOT / path).resolve()


def _is_writable_output(path: Path) -> bool:
    target_dir = path if path.suffix == "" else path.parent
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return False
    probe = target_dir / ".write_probe"
    try:
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True
    except OSError:
        return False


def resolve_output_target(requested: str, fallback_rel: str) -> Path:
    candidate = _resolved_output_path(requested)
    if _is_writable_output(candidate):
        return candidate

    fallback = _resolved_output_path(fallback_rel)
    if _is_writable_output(fallback):
        print(f"Output path not writable: {candidate}")
        print(f"Falling back to writable workspace path: {fallback}")
        return fallback

    temp_target = Path(tempfile.gettempdir()) / "quantoniumos_ai_training" / Path(fallback_rel).name
    if _is_writable_output(temp_target):
        print(f"Output path not writable: {candidate}")
        print(f"Falling back to temp path: {temp_target}")
        return temp_target
    raise SystemExit(f"No writable output path available for {requested}")


def extract_prompt_from_text(text: str) -> str:
    cleaned = _clean_text(text)
    for pattern in _USER_PATTERNS:
        match = pattern.search(cleaned)
        if match:
            prompt = _clean_text(match.group(1))
            if prompt:
                return prompt
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    if not lines:
        return ""
    return lines[0][:1000].strip()


def _iter_corpus_prompts(corpus_path: Path) -> Iterable[str]:
    with corpus_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = row.get("text")
            if not isinstance(text, str):
                continue
            prompt = extract_prompt_from_text(text)
            if prompt:
                yield prompt


def _iter_teacher_pairs(path: Path) -> Iterable[tuple[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict):
                continue
            prompt = row.get("prompt") or row.get("user") or row.get("instruction")
            answer = row.get("answer") or row.get("assistant") or row.get("response")
            if isinstance(prompt, str) and isinstance(answer, str):
                p = _clean_text(prompt)
                a = _clean_text(answer)
                if p and a:
                    yield p, a


def build_seed_prompts(
    *,
    corpus_path: Optional[str],
    log_glob: str,
    max_prompts: int,
) -> List[str]:
    prompts: List[str] = []
    seen: set[str] = set()

    if corpus_path:
        corpus_file = Path(corpus_path)
        if corpus_file.is_file():
            for prompt in _iter_corpus_prompts(corpus_file):
                if prompt in seen:
                    continue
                seen.add(prompt)
                prompts.append(prompt)
                if len(prompts) >= max_prompts:
                    return prompts

    for user_text, _assistant_text in load_chat_pairs(log_glob, max_pairs=max_prompts * 2):
        prompt = _clean_text(user_text)
        if not prompt or prompt in seen:
            continue
        seen.add(prompt)
        prompts.append(prompt)
        if len(prompts) >= max_prompts:
            break
    return prompts


def pick_teacher_model_id(explicit_teacher: str, *, local_only: bool) -> str:
    candidates: Sequence[str]
    if explicit_teacher.strip():
        candidates = [explicit_teacher.strip()]
    else:
        candidates = DEFAULT_DISTILLATION_TEACHER_CANDIDATES

    failures: List[str] = []
    for candidate in candidates:
        status = inspect_local_model_compatibility(candidate, local_only=local_only)
        if status.supported:
            return candidate
        failures.append(f"{candidate}: {status.reason}")
    raise SystemExit(
        "No compatible local teacher model found.\nTried:\n- " + "\n- ".join(failures)
    )


def _low_ram_teacher_candidates() -> Sequence[str]:
    preferred: List[str] = [
        DEFAULT_CODEGEN_MODEL_ID,
        "ai/models/huggingface/EleutherAI_gpt-neo-1.3B",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "Qwen/Qwen3-1.7B",
    ]
    seen: set[str] = set()
    ordered: List[str] = []
    for candidate in preferred + list(DEFAULT_DISTILLATION_TEACHER_CANDIDATES):
        key = candidate.strip()
        if not key or key in seen:
            continue
        seen.add(key)
        ordered.append(key)
    return tuple(ordered)


def pick_teacher_model_id_low_ram(explicit_teacher: str, *, local_only: bool) -> str:
    if explicit_teacher.strip():
        return pick_teacher_model_id(explicit_teacher, local_only=local_only)
    failures: List[str] = []
    for candidate in _low_ram_teacher_candidates():
        status = inspect_local_model_compatibility(candidate, local_only=local_only)
        if status.supported:
            return candidate
        failures.append(f"{candidate}: {status.reason}")
    raise SystemExit(
        "No compatible local teacher model found (low_ram).\nTried:\n- " + "\n- ".join(failures)
    )


def _render_teacher_prompt(tokenizer, user_prompt: str, system_prompt: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        try:
            rendered = tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            if isinstance(rendered, str) and rendered.strip():
                return rendered
        except Exception:
            pass
    return "\n".join(
        [
            f"System: {system_prompt}",
            f"User: {user_prompt}",
            "Assistant:",
        ]
    )


def _clean_teacher_reply(text: str) -> str:
    cleaned = _clean_text(text)
    for marker in ("<|im_end|>", "<|user|>", "<|assistant|>", "<|system|>", "User:", "System:"):
        if marker in cleaned:
            cleaned = cleaned.split(marker, 1)[0].strip()
    cleaned = cleaned.replace("</s>", "").strip()
    return cleaned


def generate_teacher_reply(
    model,
    tokenizer,
    torch_module,
    *,
    prompt: str,
    device,
    max_new_tokens: int,
    temperature: float,
    system_prompt: str,
) -> str:
    rendered = _render_teacher_prompt(tokenizer, prompt, system_prompt)
    batch, meta = prepare_generation_batch(
        tokenizer,
        rendered,
        max_new_tokens=max_new_tokens,
        model=model,
        device=device,
    )
    with torch_module.no_grad():
        output = model.generate(
            **batch,
            max_new_tokens=meta["max_new_tokens"],
            temperature=temperature,
            do_sample=temperature > 0.0,
            top_p=0.95,
            repetition_penalty=1.12,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    prompt_len = int(batch["input_ids"].shape[1])
    new_tokens = output[0, prompt_len:]
    decoded = tokenizer.decode(new_tokens, skip_special_tokens=True)
    cleaned = _clean_teacher_reply(decoded)
    if cleaned:
        return cleaned
    return "I need a bit more context to answer that well."


def write_distilled_corpus(
    *,
    prompts: Sequence[str],
    teacher_model_id: str,
    student_model_id: str,
    output_path: str,
    max_new_tokens: int,
    temperature: float,
    local_only: bool,
) -> Path:
    torch, AutoModelForCausalLM, AutoTokenizer = _lazy_import_generation_stack()
    teacher_status = inspect_local_model_compatibility(teacher_model_id, local_only=local_only)
    student_status = inspect_local_model_compatibility(student_model_id, local_only=local_only)
    if not teacher_status.supported:
        raise SystemExit(f"Teacher compatibility failed: {teacher_status.reason}")
    if not student_status.supported:
        raise SystemExit(f"Student compatibility failed: {student_status.reason}")

    device = _pick_device(torch)
    teacher_target = teacher_status.resolved_path or teacher_model_id
    student_target = student_status.resolved_path or student_model_id

    teacher_tokenizer = AutoTokenizer.from_pretrained(teacher_target, local_files_only=local_only)
    if teacher_tokenizer.pad_token is None:
        teacher_tokenizer.pad_token = teacher_tokenizer.eos_token

    student_tokenizer = AutoTokenizer.from_pretrained(student_target, local_files_only=local_only)
    if student_tokenizer.pad_token is None:
        student_tokenizer.pad_token = student_tokenizer.eos_token

    teacher_model = AutoModelForCausalLM.from_pretrained(
        teacher_target,
        **build_model_load_kwargs(torch, device, local_files_only=local_only),
    )
    teacher_model.eval()

    system_prompt = (
        "You are a strong local teacher model helping distill a smaller assistant. "
        "Answer clearly, concretely, and helpfully. Prefer short reasoning chains "
        "and useful final answers over filler."
    )

    old_model_id = os.environ.get("QUANTONIUM_MODEL_ID")
    os.environ["QUANTONIUM_MODEL_ID"] = student_model_id
    try:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        rows = 0
        with output_file.open("w", encoding="utf-8") as handle:
            for prompt in prompts:
                reply = generate_teacher_reply(
                    teacher_model,
                    teacher_tokenizer,
                    torch,
                    prompt=prompt,
                    device=device,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    system_prompt=system_prompt,
                )
                rendered = format_example(prompt, reply, tokenizer=student_tokenizer)
                handle.write(
                    json.dumps(
                        {
                            "text": rendered,
                            "source": f"distill:{teacher_model_id}",
                            "prompt": prompt,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                rows += 1
        meta_path = output_file.with_suffix(output_file.suffix + ".meta.json")
        meta_path.write_text(
            json.dumps(
                {
                    "teacher_model_id": teacher_model_id,
                    "student_model_id": student_model_id,
                    "rows": rows,
                    "max_new_tokens": max_new_tokens,
                    "temperature": temperature,
                    "device": str(device),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Wrote distilled corpus: {output_file}")
        print(f"Wrote corpus metadata: {meta_path}")
        return output_file
    finally:
        if old_model_id is None:
            os.environ.pop("QUANTONIUM_MODEL_ID", None)
        else:
            os.environ["QUANTONIUM_MODEL_ID"] = old_model_id


def write_distilled_corpus_from_teacher_file(
    *,
    teacher_corpus_path: Path,
    student_model_id: str,
    output_path: str,
    local_only: bool,
    max_rows: int,
) -> Path:
    _torch, _AutoModelForCausalLM, AutoTokenizer = _lazy_import_generation_stack()
    student_status = inspect_local_model_compatibility(student_model_id, local_only=local_only)
    if not student_status.supported:
        raise SystemExit(f"Student compatibility failed: {student_status.reason}")
    student_target = student_status.resolved_path or student_model_id

    student_tokenizer = AutoTokenizer.from_pretrained(student_target, local_files_only=local_only)
    if student_tokenizer.pad_token is None:
        student_tokenizer.pad_token = student_tokenizer.eos_token

    old_model_id = os.environ.get("QUANTONIUM_MODEL_ID")
    os.environ["QUANTONIUM_MODEL_ID"] = student_model_id
    try:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        rows = 0
        with output_file.open("w", encoding="utf-8") as handle:
            for prompt, answer in _iter_teacher_pairs(teacher_corpus_path):
                rendered = format_example(prompt, answer, tokenizer=student_tokenizer)
                handle.write(
                    json.dumps(
                        {
                            "text": rendered,
                            "source": f"teacher_corpus:{teacher_corpus_path}",
                            "prompt": prompt,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                rows += 1
                if rows >= max_rows:
                    break
        if rows == 0:
            raise SystemExit(
                "Teacher corpus had no usable rows. Expected JSONL with keys like "
                "{prompt,answer} or {user,assistant}."
            )
        meta_path = output_file.with_suffix(output_file.suffix + ".meta.json")
        meta_path.write_text(
            json.dumps(
                {
                    "teacher_model_id": "external_teacher_corpus",
                    "teacher_corpus_path": str(teacher_corpus_path),
                    "student_model_id": student_model_id,
                    "rows": rows,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Wrote distilled corpus from teacher file: {output_file}")
        print(f"Wrote corpus metadata: {meta_path}")
        return output_file
    finally:
        if old_model_id is None:
            os.environ.pop("QUANTONIUM_MODEL_ID", None)
        else:
            os.environ["QUANTONIUM_MODEL_ID"] = old_model_id


def run_student_training(
    *,
    student_model_id: str,
    corpus_path: Path,
    adapter_out: Path,
    epochs: int,
    batch: int,
    grad_accum: int,
    max_seq_len: int,
    lr: float,
    local_only: bool,
    rftmw_quantize_base: bool,
) -> None:
    reports_dir = adapter_out.parent.parent / "reports"
    cmd = [
        sys.executable,
        "-m",
        "src.apps.train_local_chat_lora",
        "--model",
        student_model_id,
        "--corpus",
        str(corpus_path),
        "--out",
        str(adapter_out),
        "--epochs",
        str(max(1, int(epochs))),
        "--batch",
        str(max(1, int(batch))),
        "--grad_accum",
        str(max(1, int(grad_accum))),
        "--max_seq_len",
        str(max(64, int(max_seq_len))),
        "--lr",
        str(float(lr)),
        "--target_modules",
        "auto",
        "--no_guardrails",
        "--train_report",
        str(reports_dir / "dialo_distill_trainability.json"),
        "--guardrails_report",
        str(reports_dir / "dialo_distill_guardrails.json"),
    ]
    if rftmw_quantize_base:
        cmd.append("--rftmw_quantize_base")
    if local_only:
        cmd.append("--local_only")

    print("Launching DialoGPT LoRA training:")
    print("  " + " ".join(cmd))
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", default=get_distillation_student_model_id())
    ap.add_argument("--teacher", default="", help="Optional explicit teacher model id/path.")
    ap.add_argument(
        "--teacher_corpus",
        default="",
        help=(
            "Optional JSONL file with teacher rows. "
            "Accepted keys per row: {prompt,answer} or {user,assistant}. "
            "If set, skips live teacher generation."
        ),
    )
    ap.add_argument("--corpus", default=DEFAULT_DISTILLATION_PROMPT_CORPUS)
    ap.add_argument("--logs", default=DEFAULT_DISTILLATION_LOG_GLOB)
    ap.add_argument("--distill_out", default=DEFAULT_DISTILLATION_CORPUS_OUT)
    ap.add_argument("--adapter_out", default=DEFAULT_DISTILLATION_ADAPTER_OUT)
    ap.add_argument("--max_prompts", type=int, default=64)
    ap.add_argument("--max_new_tokens", type=int, default=96)
    ap.add_argument("--teacher_temperature", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--max_seq_len", type=int, default=384)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--local_only", action="store_true")
    ap.add_argument("--skip_train", action="store_true")
    ap.add_argument(
        "--low_ram",
        action="store_true",
        help=(
            "Favor low-memory behavior: prefer smaller local teachers, reduce "
            "default prompt/sequence pressure, and load with float16."
        ),
    )
    ap.add_argument(
        "--rftmw_quantize_base",
        action="store_true",
        help="Train adapter after RFTMW quantize/dequantize pre-stage for bits->wave runtime alignment.",
    )
    args = ap.parse_args()

    if args.low_ram:
        os.environ.setdefault("QUANTONIUM_LOCAL_LOAD_DTYPE", "float16")
        args.max_prompts = min(max(1, int(args.max_prompts)), 32)
        args.max_new_tokens = min(max(1, int(args.max_new_tokens)), 80)
        args.max_seq_len = min(max(64, int(args.max_seq_len)), 256)
        args.batch = 1
        args.grad_accum = max(16, int(args.grad_accum))
        if args.epochs > 1:
            args.epochs = 1

    distill_out = resolve_output_target(
        args.distill_out,
        ".pytest_tmp/ai_training/datasets/dialo_distill_teacher.jsonl",
    )
    adapter_out = resolve_output_target(
        args.adapter_out,
        ".pytest_tmp/ai_training/models/dialo_distill_lora",
    )
    print(f"Student model: {args.student}")
    print(f"Distilled corpus path: {distill_out}")
    print(f"Adapter output path: {adapter_out}")
    teacher_corpus_value = args.teacher_corpus.strip()
    if teacher_corpus_value:
        teacher_corpus_path = Path(teacher_corpus_value)
        if not teacher_corpus_path.is_absolute():
            teacher_corpus_path = (REPO_ROOT / teacher_corpus_path).resolve()
        if not teacher_corpus_path.is_file():
            raise SystemExit(f"Teacher corpus not found: {teacher_corpus_path}")
        print(f"Teacher source: external corpus ({teacher_corpus_path})")
        corpus_path = write_distilled_corpus_from_teacher_file(
            teacher_corpus_path=teacher_corpus_path,
            student_model_id=args.student,
            output_path=str(distill_out),
            local_only=args.local_only,
            max_rows=max(1, int(args.max_prompts)),
        )
    else:
        prompts = build_seed_prompts(
            corpus_path=args.corpus.strip() or None,
            log_glob=args.logs,
            max_prompts=max(1, int(args.max_prompts)),
        )
        if not prompts:
            raise SystemExit("No prompts found for distillation.")

        if args.low_ram:
            teacher_model_id = pick_teacher_model_id_low_ram(args.teacher, local_only=args.local_only)
        else:
            teacher_model_id = pick_teacher_model_id(args.teacher, local_only=args.local_only)
        print(f"Teacher source: model ({teacher_model_id})")
        print(f"Distillation prompts: {len(prompts)}")
        corpus_path = write_distilled_corpus(
            prompts=prompts,
            teacher_model_id=teacher_model_id,
            student_model_id=args.student,
            output_path=str(distill_out),
            max_new_tokens=max(1, int(args.max_new_tokens)),
            temperature=max(0.0, float(args.teacher_temperature)),
            local_only=args.local_only,
        )

    if args.skip_train:
        print("Skipping student training after corpus generation.")
        return

    run_student_training(
        student_model_id=args.student,
        corpus_path=corpus_path,
        adapter_out=adapter_out,
        epochs=args.epochs,
        batch=args.batch,
        grad_accum=args.grad_accum,
        max_seq_len=args.max_seq_len,
        lr=args.lr,
        local_only=args.local_only,
        rftmw_quantize_base=args.rftmw_quantize_base,
    )


if __name__ == "__main__":
    main()
