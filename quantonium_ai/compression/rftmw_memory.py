#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-quantoniumos-Claims-NC
# Copyright (C) 2025-2026 Luis M. Minier / quantoniumos
#
# This file practices Claims 1 & 4 of USPTO Application 19/169,399.
# Licensed under LICENSE-CLAIMS-NC.md — research / education ONLY.
# Commercial use requires a separate patent license.
# See docs/project/CLAIMS_PRACTICING_FILES.txt
#
# Migrated from quantonium_os_src/engine/rftmw_memory.py
# sys.path mutations removed.
# Import path updated:
#   FROM: algorithms.rft.core.resonant_fourier_transform
#   TO:   quantonium_ai.compression._rft_core.resonant_fourier_transform
"""
RFTMW Memory Abstraction Layer
===============================

The middleware between LLM models and memory/compute.  Transparently
compresses and decompresses:

  1. **Model weights** — RFT for highly-structured tensors (spectral
     entropy < 0.40 AND reconstruction error < 8%), INT8+zlib elsewhere
  2. **KV-cache** — Rolling RFT compression on cached key/value tensors,
     with configurable eviction policy
  3. **Activations** — Optional streaming compression for activations
     between layers (reduces memory bandwidth)

Usage::

    from quantonium_ai.compression.rftmw_memory import RFTMWMemoryLayer

    mem = RFTMWMemoryLayer()
    mem.ingest_model(model)
    mem.print_report()
    w = mem.get_weight("transformer.wte.weight")
    mem.compress_kv(keys, values)
    k, v = mem.decompress_kv(...)
"""
from __future__ import annotations

import io
import json as _json
import os
import struct
import time
import zlib
from dataclasses import dataclass, field, asdict
from enum import Enum, auto
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from quantonium_ai.compression._rft_core.resonant_fourier_transform import PHI, rft_basis_matrix
from quantonium_ai.compression._rft_core.routing import TransformType, classify_signal

# Optional native acceleration module
try:
    import rftmw_native as _rftmw_native  # type: ignore
    _HAS_RFTMW_NATIVE = True
except Exception:  # noqa: BLE001
    _rftmw_native = None
    _HAS_RFTMW_NATIVE = False


def _hybrid_phase_vector(n: int) -> np.ndarray:
    k = np.arange(n, dtype=np.float64)
    theta = 2.0 * np.pi * np.mod((k + 1.0) * PHI, 1.0)
    return np.exp(1j * theta).astype(np.complex128, copy=False)


def _hybrid_forward(x: np.ndarray) -> np.ndarray:
    """O(N log N) hybrid forward: Y = E ⊙ FFT(x) / sqrt(N)."""
    x = np.asarray(x, dtype=np.float64)
    n = int(x.size)
    e = _hybrid_phase_vector(n)
    return e * (np.fft.fft(x.astype(np.complex128, copy=False)) / np.sqrt(float(n)))


def _hybrid_inverse(y: np.ndarray) -> np.ndarray:
    """O(N log N) hybrid inverse: x = IFFT(conj(E) ⊙ Y) * sqrt(N)."""
    y = np.asarray(y, dtype=np.complex128)
    n = int(y.size)
    e = _hybrid_phase_vector(n)
    return (np.fft.ifft(np.conj(e) * y) * np.sqrt(float(n))).real


def _get_rft_impl() -> str:
    impl = os.getenv("QUANTONIUM_RFTMW_RFT_IMPL", "canonical").strip().lower()
    return impl if impl in {"canonical", "hybrid"} else "canonical"


def _kv_prefers_rft(keys: np.ndarray) -> bool:
    sig_type, _ = classify_signal(keys.flatten())
    return sig_type in (
        TransformType.RFT_GOLDEN,
        TransformType.RFT_HARMONIC,
        TransformType.RFT_FIBONACCI,
    )


# ===================================================================
# Enums & dataclasses
# ===================================================================

class CompressionMethod(Enum):
    RFT = auto()
    INT8_ZLIB = auto()
    NONE = auto()


@dataclass
class TensorSlot:
    name: str
    original_shape: Tuple[int, ...]
    original_dtype: str
    original_bytes: int
    method: CompressionMethod
    compressed_data: bytes
    compressed_bytes: int
    spectral_entropy: float
    reconstruction_error: float


@dataclass
class KVCacheSlot:
    layer_idx: int
    seq_len: int
    num_heads: int
    head_dim: int
    key_data: bytes
    value_data: bytes
    key_bytes: int
    value_bytes: int
    original_bytes: int
    method: CompressionMethod


@dataclass
class MemoryReport:
    total_original_bytes: int = 0
    total_compressed_bytes: int = 0
    rft_layers: int = 0
    int8_layers: int = 0
    skip_layers: int = 0
    kv_original_bytes: int = 0
    kv_compressed_bytes: int = 0
    kv_layers: int = 0


# ===================================================================
# Core compression primitives
# ===================================================================

def _spectral_entropy(w: np.ndarray) -> float:
    flat = w.flatten().astype(np.float64)
    n = len(flat)
    if n < 4:
        return 1.0
    amax = np.abs(flat).max()
    if amax < 1e-30:
        return 1.0
    flat = flat / amax
    fft = np.fft.rfft(flat)
    power = np.abs(fft) ** 2
    total = power.sum()
    if total < 1e-30:
        return 1.0
    p = power / total
    p = p[p > 0]
    H = -np.sum(p * np.log2(p))
    Hmax = np.log2(len(fft))
    return float(H / Hmax) if Hmax > 0 else 1.0


def _compress_rft(
    w: np.ndarray,
    keep_ratio: float = 0.20,
    mag_bits: int = 12,
    phase_bits: int = 10,
    *,
    rft_impl: Optional[str] = None,
) -> Tuple[bytes, float]:
    impl = (rft_impl or _get_rft_impl()).strip().lower()
    if impl not in {"canonical", "hybrid"}:
        impl = "canonical"

    flat = w.flatten().astype(np.float64)
    N = len(flat)
    BLOCK = min(N, 1024)
    n_blocks = (N + BLOCK - 1) // BLOCK

    Phi = None
    PhiH = None
    if impl == "canonical":
        Phi = rft_basis_matrix(BLOCK, BLOCK, use_gram_normalization=True)
        PhiH = Phi.conj().T

    all_mags_q: list[np.ndarray] = []
    all_phases_q: list[np.ndarray] = []
    block_peaks: list[float] = []

    max_mag_val = (1 << mag_bits) - 1
    max_phase_val = (1 << phase_bits) - 1

    for bi in range(n_blocks):
        start = bi * BLOCK
        end = min(start + BLOCK, N)
        block = flat[start:end]
        blen = len(block)
        if blen < BLOCK:
            block = np.pad(block, (0, BLOCK - blen))

        if impl == "hybrid":
            if _HAS_RFTMW_NATIVE and hasattr(_rftmw_native, "forward_hybrid"):
                coeffs = _rftmw_native.forward_hybrid(np.ascontiguousarray(block))
            else:
                coeffs = _hybrid_forward(block)
        else:
            coeffs = PhiH @ block
        mags = np.abs(coeffs)
        phases = np.angle(coeffs)

        k = max(1, int(BLOCK * keep_ratio))
        if k < BLOCK:
            thresh = np.sort(mags)[::-1][k - 1]
            mask = mags >= thresh
            mags = mags * mask
            phases = phases * mask

        peak = mags.max() + 1e-15
        block_peaks.append(peak)

        mq = np.clip((mags / peak * max_mag_val), 0, max_mag_val).astype(np.uint16)
        pn = (phases + np.pi) / (2 * np.pi)
        pq = np.clip((pn * max_phase_val), 0, max_phase_val).astype(np.uint16)
        all_mags_q.append(mq)
        all_phases_q.append(pq)

    buf = io.BytesIO()
    ver = 2
    impl_id = 1 if impl == "hybrid" else 0
    buf.write(b"RFTB")
    buf.write(struct.pack(">B B", ver, impl_id))
    buf.write(struct.pack(">III", N, BLOCK, n_blocks))
    buf.write(struct.pack(">B B d", mag_bits, phase_bits, keep_ratio))
    for p in block_peaks:
        buf.write(struct.pack('>d', p))
    payload = b''.join(mq.tobytes() + pq.tobytes()
                       for mq, pq in zip(all_mags_q, all_phases_q))
    compressed_payload = zlib.compress(payload, 9)
    buf.write(struct.pack('>I', len(compressed_payload)))
    buf.write(compressed_payload)
    blob = buf.getvalue()

    recon = _decompress_rft_blob(blob)[:N]
    err = np.linalg.norm(flat - recon) / (np.linalg.norm(flat) + 1e-15)
    return blob, float(err)


def _decompress_rft_blob(blob: bytes) -> np.ndarray:
    buf = io.BytesIO(blob)
    impl = "canonical"
    header4 = buf.read(4)
    if header4 == b"RFTB":
        ver, impl_id = struct.unpack(">B B", buf.read(2))
        if ver != 2:
            raise ValueError(f"Unsupported RFT blob version: {ver}")
        N, BLOCK, n_blocks = struct.unpack(">III", buf.read(12))
        mag_bits, phase_bits, keep_ratio = struct.unpack(">B B d", buf.read(10))
        impl = "hybrid" if impl_id == 1 else "canonical"
    else:
        rest = buf.read(10)
        N, BLOCK, n_blocks, mag_bits, phase_bits = struct.unpack(">IIIB B", header4 + rest)
        keep_ratio = struct.unpack(">d", buf.read(8))[0]

    max_mag_val = (1 << mag_bits) - 1
    max_phase_val = (1 << phase_bits) - 1
    block_peaks = [struct.unpack('>d', buf.read(8))[0] for _ in range(n_blocks)]
    comp_len = struct.unpack('>I', buf.read(4))[0]
    payload = zlib.decompress(buf.read(comp_len))

    Phi = None
    if impl == "canonical":
        Phi = rft_basis_matrix(BLOCK, BLOCK, use_gram_normalization=True)

    offset = 0
    bytes_per_block = BLOCK * 2 * 2
    out_blocks: list[np.ndarray] = []

    for bi in range(n_blocks):
        chunk = payload[offset:offset + bytes_per_block]
        offset += bytes_per_block
        mq = np.frombuffer(chunk[:BLOCK * 2], dtype=np.uint16).copy()
        pq = np.frombuffer(chunk[BLOCK * 2:], dtype=np.uint16).copy()
        peak = block_peaks[bi]
        mags = mq.astype(np.float64) / max_mag_val * peak
        phases = pq.astype(np.float64) / max_phase_val * 2 * np.pi - np.pi
        coeffs = mags * np.exp(1j * phases)
        if impl == "hybrid":
            if _HAS_RFTMW_NATIVE and hasattr(_rftmw_native, "inverse_hybrid"):
                block = _rftmw_native.inverse_hybrid(np.ascontiguousarray(coeffs.astype(np.complex128))).astype(np.float64)
            else:
                block = _hybrid_inverse(coeffs)
        else:
            block = (Phi @ coeffs).real
        out_blocks.append(block)

    return np.concatenate(out_blocks)[:N]


_INT8_GROUP_SIZE = 128
_INT8_STREAM_CHUNK_ELEMS = 4_194_304


def _compress_int8_zlib_chunks(
    chunks: Iterable[np.ndarray],
    total_elems: int,
) -> Tuple[bytes, float]:
    N = int(total_elems)
    G = _INT8_GROUP_SIZE
    n_groups = (N + G - 1) // G
    gmins = np.empty(n_groups, dtype=np.float64)
    scales = np.empty(n_groups, dtype=np.float64)
    compression_level = 9
    if N >= 50_000_000:
        compression_level = 1
    elif N >= 5_000_000:
        compression_level = 3
    compressor = zlib.compressobj(level=compression_level)
    compressed_parts: list[bytes] = []
    sq_err = 0.0
    sq_norm = 0.0
    group_offset = 0
    carry = np.empty(0, dtype=np.float32)
    measure_error = N < 20_000_000

    def _consume(chunk_valid: np.ndarray) -> None:
        nonlocal sq_err, sq_norm, group_offset
        valid = int(chunk_valid.size)
        if valid <= 0:
            return
        if valid % G != 0:
            padded = np.zeros(((valid + G - 1) // G) * G, dtype=np.float32)
            padded[:valid] = chunk_valid
            work = padded
        else:
            work = chunk_valid
        groups = work.reshape(-1, G)
        local_gmins = groups.min(axis=1).astype(np.float64)
        local_gmaxs = groups.max(axis=1).astype(np.float64)
        local_scales = (local_gmaxs - local_gmins) / 255.0
        local_scales[local_scales == 0] = 1.0
        local_gmins32 = local_gmins.astype(np.float32)
        local_scales32 = local_scales.astype(np.float32)
        q = np.clip(
            np.round((groups - local_gmins32[:, None]) / local_scales32[:, None]),
            0, 255,
        ).astype(np.uint8)
        compressed_parts.append(compressor.compress(q.tobytes()))
        local_group_count = groups.shape[0]
        gmins[group_offset:group_offset + local_group_count] = local_gmins
        scales[group_offset:group_offset + local_group_count] = local_scales
        group_offset += local_group_count
        recon = (
            q.astype(np.float32) * local_scales32[:, None]
            + local_gmins32[:, None]
        ).reshape(-1)[:valid]
        if measure_error:
            delta = chunk_valid.astype(np.float64) - recon.astype(np.float64)
            sq_err += float(np.dot(delta, delta))
            chunk_valid64 = chunk_valid.astype(np.float64)
            sq_norm += float(np.dot(chunk_valid64, chunk_valid64))

    for raw_chunk in chunks:
        chunk = np.asarray(raw_chunk, dtype=np.float32).reshape(-1)
        if chunk.size == 0:
            continue
        if carry.size:
            chunk = np.concatenate((carry, chunk))
            carry = np.empty(0, dtype=np.float32)
        remainder = int(chunk.size % G)
        if remainder:
            carry = chunk[-remainder:].copy()
            chunk = chunk[:-remainder]
        if chunk.size:
            _consume(chunk)

    if carry.size:
        _consume(carry)

    compressed_parts.append(compressor.flush())
    compressed = b"".join(part for part in compressed_parts if part)

    buf = io.BytesIO()
    buf.write(struct.pack('>I I I', N, n_groups, G))
    for gi in range(n_groups):
        buf.write(struct.pack('>d d', gmins[gi], scales[gi]))
    buf.write(struct.pack('>I', len(compressed)))
    buf.write(compressed)
    blob = buf.getvalue()
    err = float(np.sqrt(sq_err) / (np.sqrt(sq_norm) + 1e-15)) if measure_error else 0.0
    return blob, err


def _compress_int8_zlib(w: np.ndarray) -> Tuple[bytes, float]:
    flat = np.asarray(w).reshape(-1)
    N = len(flat)
    chunk_elems = max(G := _INT8_GROUP_SIZE, (_INT8_STREAM_CHUNK_ELEMS // G) * G)

    def _iter_chunks():
        for start in range(0, N, chunk_elems):
            yield np.asarray(flat[start:min(start + chunk_elems, N)], dtype=np.float32)

    return _compress_int8_zlib_chunks(_iter_chunks(), N)


def _decompress_int8_blob(blob: bytes) -> np.ndarray:
    buf = io.BytesIO(blob)
    N, n_groups, G = struct.unpack('>I I I', buf.read(12))
    gmins = np.empty(n_groups, dtype=np.float64)
    scales = np.empty(n_groups, dtype=np.float64)
    for gi in range(n_groups):
        gmins[gi], scales[gi] = struct.unpack('>d d', buf.read(16))
    comp_len = struct.unpack('>I', buf.read(4))[0]
    q = np.frombuffer(zlib.decompress(buf.read(comp_len)), dtype=np.uint8).reshape(n_groups, G)
    recon = (q.astype(np.float32) * scales[:, None].astype(np.float32)
             + gmins[:, None].astype(np.float32))
    return recon.flatten()[:N]


def _compress_kv_tensor(t: np.ndarray, method: CompressionMethod,
                         keep_ratio: float = 0.30) -> Tuple[bytes, int]:
    orig = t.nbytes
    if method == CompressionMethod.RFT:
        blob, _ = _compress_rft(t, keep_ratio=keep_ratio, mag_bits=10, phase_bits=8,
                                  rft_impl=_get_rft_impl())
    else:
        blob, _ = _compress_int8_zlib(t)
    return blob, orig


def _decompress_kv_tensor(blob: bytes, method: CompressionMethod,
                           shape: Tuple[int, ...]) -> np.ndarray:
    if method == CompressionMethod.RFT:
        flat = _decompress_rft_blob(blob)
    else:
        flat = _decompress_int8_blob(blob)
    return flat[:int(np.prod(shape))].reshape(shape)


# ===================================================================
# Main memory layer
# ===================================================================

class RFTMWMemoryLayer:
    """
    Middleware memory abstraction layer for LLM inference.
    USPTO Application 19/169,399 — Claims 1 & 4.
    """

    ENTROPY_THRESHOLD = 0.40
    MIN_COMPRESS_SIZE = 512
    WEIGHT_KEEP_RATIO = 0.30
    KV_KEEP_RATIO = 0.30
    MAX_RFT_ERROR = 0.08

    def __init__(
        self,
        entropy_threshold: float = 0.40,
        weight_keep_ratio: float = 0.30,
        kv_keep_ratio: float = 0.30,
        max_rft_error: float = 0.08,
        max_rft_elements: Optional[int] = 2_000_000,
    ):
        self.entropy_threshold = entropy_threshold
        self.weight_keep_ratio = weight_keep_ratio
        self.kv_keep_ratio = kv_keep_ratio
        self.max_rft_error = max_rft_error
        self.max_rft_elements = max_rft_elements
        self._rft_impl = _get_rft_impl()
        self._weights: Dict[str, TensorSlot] = {}
        self._kv_cache: Dict[int, KVCacheSlot] = {}
        self._report = MemoryReport()
        self._loaded_from_pack: Optional[str] = None

    _PACK_MAGIC = b"RFTMWPK1"
    _PACK_VERSION = 1

    def save_pack(self, path: str, *, extra_meta: Optional[Dict[str, Any]] = None) -> None:
        from pathlib import Path
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        index: List[Dict[str, Any]] = []
        blob_parts: List[bytes] = []
        offset = 0
        for name, slot in self._weights.items():
            blob = slot.compressed_data
            blob_parts.append(blob)
            index.append({
                "name": name,
                "original_shape": list(slot.original_shape),
                "original_dtype": slot.original_dtype,
                "original_bytes": slot.original_bytes,
                "method": slot.method.name,
                "compressed_bytes": slot.compressed_bytes,
                "spectral_entropy": slot.spectral_entropy,
                "reconstruction_error": slot.reconstruction_error,
                "offset": offset,
                "length": len(blob),
            })
            offset += len(blob)
        header: Dict[str, Any] = {
            "format_version": self._PACK_VERSION,
            "entropy_threshold": self.entropy_threshold,
            "weight_keep_ratio": self.weight_keep_ratio,
            "kv_keep_ratio": self.kv_keep_ratio,
            "max_rft_error": self.max_rft_error,
            "weights": index,
            "report": asdict(self._report),
        }
        if extra_meta:
            header["meta"] = dict(extra_meta)
        header_bytes = _json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        with out.open("wb") as f:
            f.write(self._PACK_MAGIC)
            f.write(struct.pack("<Q", len(header_bytes)))
            f.write(header_bytes)
            for part in blob_parts:
                f.write(part)

    def load_pack(self, path: str) -> Dict[str, Any]:
        from pathlib import Path
        p = Path(path)
        with p.open("rb") as f:
            magic = f.read(8)
            if magic != self._PACK_MAGIC:
                raise ValueError(f"Invalid pack magic: {magic!r}")
            (hdr_len,) = struct.unpack("<Q", f.read(8))
            header = _json.loads(f.read(hdr_len).decode("utf-8"))
            if int(header.get("format_version", 0)) != self._PACK_VERSION:
                raise ValueError(f"Unsupported pack version: {header.get('format_version')}")
            weights = header.get("weights") or []
            base = f.tell()
            self.entropy_threshold = float(header.get("entropy_threshold", self.entropy_threshold))
            self.weight_keep_ratio = float(header.get("weight_keep_ratio", self.weight_keep_ratio))
            self.kv_keep_ratio = float(header.get("kv_keep_ratio", self.kv_keep_ratio))
            self.max_rft_error = float(header.get("max_rft_error", self.max_rft_error))
            self._weights = {}
            for rec in weights:
                f.seek(base + int(rec["offset"]))
                blob = f.read(int(rec["length"]))
                self._weights[rec["name"]] = TensorSlot(
                    name=rec["name"],
                    original_shape=tuple(rec["original_shape"]),
                    original_dtype=rec["original_dtype"],
                    original_bytes=int(rec["original_bytes"]),
                    method=CompressionMethod[rec["method"]],
                    compressed_data=blob,
                    compressed_bytes=int(rec.get("compressed_bytes", len(blob))),
                    spectral_entropy=float(rec.get("spectral_entropy", 1.0)),
                    reconstruction_error=float(rec.get("reconstruction_error", 0.0)),
                )
            rep = header.get("report")
            if isinstance(rep, dict):
                try:
                    self._report = MemoryReport(**rep)
                except Exception:
                    self._report = MemoryReport()
        self._loaded_from_pack = str(p)
        return header

    def ingest_tensor(self, name: str, w: np.ndarray,
                      force_method: Optional[CompressionMethod] = None) -> TensorSlot:
        original_bytes = w.nbytes
        numel = w.size

        if numel < self.MIN_COMPRESS_SIZE:
            slot = TensorSlot(
                name=name, original_shape=w.shape, original_dtype=str(w.dtype),
                original_bytes=original_bytes, method=CompressionMethod.NONE,
                compressed_data=w.tobytes(), compressed_bytes=original_bytes,
                spectral_entropy=1.0, reconstruction_error=0.0,
            )
            self._weights[name] = slot
            self._report.skip_layers += 1
            return slot

        force_int8 = force_method == CompressionMethod.INT8_ZLIB
        oversize_for_rft = (
            force_method is None
            and self.max_rft_elements is not None
            and numel > int(self.max_rft_elements)
        )

        entropy = 1.0
        is_near_constant = False
        if not force_int8 and not oversize_for_rft:
            entropy = _spectral_entropy(w)
            flat64 = w.reshape(-1).astype(np.float64)
            amax = float(np.max(np.abs(flat64))) if flat64.size else 0.0
            if amax < 1e-30:
                is_near_constant = True
            else:
                variance_norm = float(np.var(flat64 / amax))
                is_near_constant = variance_norm < 1e-8

        if force_method is not None:
            method = force_method
        elif oversize_for_rft:
            method = CompressionMethod.INT8_ZLIB
        elif is_near_constant:
            method = CompressionMethod.INT8_ZLIB
        elif entropy < self.entropy_threshold:
            method = CompressionMethod.RFT
        else:
            method = CompressionMethod.INT8_ZLIB

        if method == CompressionMethod.RFT:
            if self.max_rft_elements is not None and numel > int(self.max_rft_elements):
                method = CompressionMethod.INT8_ZLIB
                blob, err = _compress_int8_zlib(w)
                self._report.int8_layers += 1
            else:
                blob, err = _compress_rft(w, keep_ratio=self.weight_keep_ratio,
                                           rft_impl=self._rft_impl)
            if force_method is None and err > self.max_rft_error:
                blob_i8, err_i8 = _compress_int8_zlib(w)
                if err_i8 < err:
                    blob, err, method = blob_i8, err_i8, CompressionMethod.INT8_ZLIB
            if method == CompressionMethod.RFT:
                self._report.rft_layers += 1
            else:
                self._report.int8_layers += 1
        else:
            blob, err = _compress_int8_zlib(w)
            self._report.int8_layers += 1

        slot = TensorSlot(
            name=name, original_shape=w.shape, original_dtype=str(w.dtype),
            original_bytes=original_bytes, method=method,
            compressed_data=blob, compressed_bytes=len(blob),
            spectral_entropy=entropy, reconstruction_error=err,
        )
        self._weights[name] = slot
        self._report.total_original_bytes += original_bytes
        self._report.total_compressed_bytes += len(blob)
        return slot

    def ingest_streamed_tensor(
        self, name: str, chunks: Iterable[np.ndarray], *,
        original_shape: Tuple[int, ...], original_dtype: str, original_bytes: int,
    ) -> TensorSlot:
        numel = int(np.prod(original_shape))
        if numel < self.MIN_COMPRESS_SIZE:
            arr = np.concatenate([np.asarray(c, dtype=np.float32).reshape(-1) for c in chunks])
            return self.ingest_tensor(name, arr.reshape(original_shape),
                                      force_method=CompressionMethod.NONE)
        blob, err = _compress_int8_zlib_chunks(chunks, numel)
        slot = TensorSlot(
            name=name, original_shape=original_shape, original_dtype=original_dtype,
            original_bytes=original_bytes, method=CompressionMethod.INT8_ZLIB,
            compressed_data=blob, compressed_bytes=len(blob),
            spectral_entropy=1.0, reconstruction_error=err,
        )
        self._weights[name] = slot
        self._report.int8_layers += 1
        self._report.total_original_bytes += original_bytes
        self._report.total_compressed_bytes += len(blob)
        return slot

    def ingest_model(self, model: Any, *, layer_limit: Optional[int] = None,
                      verbose: bool = True) -> MemoryReport:
        t0 = time.perf_counter()
        count = 0
        if verbose:
            print("=" * 72)
            print("RFTMW MEMORY LAYER - Ingesting model weights")
            print("=" * 72)
        for name, param in model.named_parameters():
            if layer_limit is not None and count >= layer_limit:
                break
            p = param.detach() if hasattr(param, "detach") else param
            w = None
            if hasattr(p, "to") and hasattr(p, "cpu") and hasattr(p, "numpy"):
                try:
                    import torch
                    w = p.to(dtype=torch.float32).cpu().numpy()
                except Exception:
                    w = None
            if w is None:
                if hasattr(p, "cpu"):
                    p = p.cpu()
                if hasattr(p, "numpy"):
                    w = p.numpy()
                elif isinstance(p, np.ndarray):
                    w = p
                else:
                    raise TypeError(f"Unsupported parameter type for {name}: {type(param)!r}")
            w = np.asarray(w)
            slot = self.ingest_tensor(name, w)
            count += 1
            if verbose:
                ratio = slot.original_bytes / max(slot.compressed_bytes, 1)
                tag = "RFT" if slot.method == CompressionMethod.RFT else (
                    "INT8" if slot.method == CompressionMethod.INT8_ZLIB else "skip")
                print(f"  {name[:55]:<55} {ratio:>6.2f}x  H={slot.spectral_entropy:.3f}  "
                      f"err={slot.reconstruction_error*100:.3f}%  {tag}")
        elapsed = time.perf_counter() - t0
        if verbose:
            print(f"\nIngested {count} layers in {elapsed:.1f}s")
            self.print_report()
        return self._report

    def get_weight(self, name: str) -> np.ndarray:
        slot = self._weights[name]
        if slot.method == CompressionMethod.NONE:
            return np.frombuffer(slot.compressed_data,
                                 dtype=np.dtype(slot.original_dtype)).reshape(slot.original_shape)
        elif slot.method == CompressionMethod.RFT:
            flat = _decompress_rft_blob(slot.compressed_data)
            return flat[:int(np.prod(slot.original_shape))].reshape(slot.original_shape).astype(np.float32)
        else:
            flat = _decompress_int8_blob(slot.compressed_data)
            return flat[:int(np.prod(slot.original_shape))].reshape(slot.original_shape)

    def get_state_dict(self) -> Dict[str, Any]:
        import torch
        return {name: torch.from_numpy(self.get_weight(name)) for name in self._weights}

    def weight_names(self) -> List[str]:
        return list(self._weights.keys())

    def compress_kv(self, layer_idx: int, keys: np.ndarray, values: np.ndarray,
                    method: Optional[CompressionMethod] = None) -> KVCacheSlot:
        original_bytes = keys.nbytes + values.nbytes
        if method is None:
            method = CompressionMethod.RFT if _kv_prefers_rft(keys) else CompressionMethod.INT8_ZLIB
        k_blob, _ = _compress_kv_tensor(keys, method, keep_ratio=self.kv_keep_ratio)
        v_blob, _ = _compress_kv_tensor(values, method, keep_ratio=self.kv_keep_ratio)
        slot = KVCacheSlot(
            layer_idx=layer_idx,
            seq_len=keys.shape[-2] if keys.ndim >= 3 else keys.shape[0],
            num_heads=keys.shape[-3] if keys.ndim >= 4 else 1,
            head_dim=keys.shape[-1] if keys.ndim >= 2 else keys.shape[0],
            key_data=k_blob, value_data=v_blob,
            key_bytes=len(k_blob), value_bytes=len(v_blob),
            original_bytes=original_bytes, method=method,
        )
        self._kv_cache[layer_idx] = slot
        self._report.kv_original_bytes += original_bytes
        self._report.kv_compressed_bytes += len(k_blob) + len(v_blob)
        self._report.kv_layers += 1
        return slot

    def decompress_kv(self, layer_idx: int, key_shape: Tuple[int, ...],
                       value_shape: Tuple[int, ...]) -> Tuple[np.ndarray, np.ndarray]:
        slot = self._kv_cache[layer_idx]
        return (_decompress_kv_tensor(slot.key_data, slot.method, key_shape),
                _decompress_kv_tensor(slot.value_data, slot.method, value_shape))

    def evict_kv(self, layer_idx: int) -> None:
        if layer_idx in self._kv_cache:
            slot = self._kv_cache.pop(layer_idx)
            self._report.kv_compressed_bytes -= (slot.key_bytes + slot.value_bytes)
            self._report.kv_original_bytes -= slot.original_bytes
            self._report.kv_layers -= 1

    def evict_all_kv(self) -> None:
        self._kv_cache.clear()
        self._report.kv_original_bytes = 0
        self._report.kv_compressed_bytes = 0
        self._report.kv_layers = 0

    def print_report(self):
        r = self._report
        print()
        print("-" * 72)
        print("RFTMW MEMORY REPORT")
        print("-" * 72)
        orig_mb = r.total_original_bytes / 1024 / 1024
        comp_mb = r.total_compressed_bytes / 1024 / 1024
        ratio = r.total_original_bytes / max(r.total_compressed_bytes, 1)
        savings_pct = (1 - r.total_compressed_bytes / max(r.total_original_bytes, 1)) * 100
        print(f"  Weights:")
        print(f"    Original:     {orig_mb:>8.2f} MB")
        print(f"    Compressed:   {comp_mb:>8.2f} MB  ({ratio:.2f}x, {savings_pct:.1f}% saved)")
        print(f"    RFT layers:   {r.rft_layers}")
        print(f"    INT8 layers:  {r.int8_layers}")
        print(f"    Skipped:      {r.skip_layers}")
        if r.kv_layers > 0:
            kv_ratio = r.kv_original_bytes / max(r.kv_compressed_bytes, 1)
            print(f"  KV-Cache:")
            print(f"    Original:     {r.kv_original_bytes/1024/1024:>8.2f} MB")
            print(f"    Compressed:   {r.kv_compressed_bytes/1024/1024:>8.2f} MB  ({kv_ratio:.2f}x)")
            print(f"    Layers:       {r.kv_layers}")
        total_orig = r.total_original_bytes + r.kv_original_bytes
        total_comp = r.total_compressed_bytes + r.kv_compressed_bytes
        total_ratio = total_orig / max(total_comp, 1)
        print(f"  TOTAL:          {total_orig/1024/1024:.2f} MB -> "
              f"{total_comp/1024/1024:.2f} MB ({total_ratio:.2f}x)")
        print("-" * 72)

    def layer_report(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": name,
                "shape": slot.original_shape,
                "method": slot.method.name,
                "original_mb": slot.original_bytes / 1024 / 1024,
                "compressed_mb": slot.compressed_bytes / 1024 / 1024,
                "ratio": slot.original_bytes / max(slot.compressed_bytes, 1),
                "spectral_entropy": slot.spectral_entropy,
                "reconstruction_error": slot.reconstruction_error,
            }
            for name, slot in self._weights.items()
        ]
