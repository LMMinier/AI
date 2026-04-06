# SPDX-License-Identifier: LicenseRef-quantoniumos-Claims-NC
# Copyright (C) 2026 Luis M. Minier / quantoniumos
# migrated from quantonium_os_src/engine/rft_compress.py
# This file is listed in CLAIMS_PRACTICING_FILES.txt and is licensed
# under LICENSE-CLAIMS-NC.md (research/education only). Commercial
# rights require a separate patent license from the author.
"""
Unified RFT Compression Entry Point
=====================================

Single public API that sequences all compression decisions:

  DECISION 1  unified_transform_scheduler
              Which compute backend executes the transform?

  DECISION 2  algorithms/rft/routing.py
              Which codec variant fits this signal?

  R-D CHECK   algorithms/rft/compression/entropy.py

  CODEC       algorithms/rft/compression/rft_vertex_codec.py
              algorithms/rft/hybrids/rft_hybrid_codec.py

  SERIALISE   algorithms/rft/compression/rft_binary_pack.py  -> .rftb bytes
  ENTROPY     algorithms/rft/compression/ans.py              -> ANS final pass
"""

from __future__ import annotations

import io
import json
import os
import struct
import sys
import zlib
from typing import Optional, Tuple

import numpy as np


def _import_scheduler():
    from algorithms.rft.unified_transform_scheduler import UnifiedTransformScheduler, Backend
    return UnifiedTransformScheduler, Backend

def _import_routing():
    from algorithms.rft.routing import classify_signal, TransformType
    return classify_signal, TransformType

def _import_entropy():
    from algorithms.rft.compression.entropy import calculate_rd_point, estimate_bitrate, uniform_quantizer
    return calculate_rd_point, estimate_bitrate, uniform_quantizer

def _import_hybrid_codec():
    from algorithms.rft.hybrids.rft_hybrid_codec import RFTHybridCodec
    return RFTHybridCodec

def _import_pack():
    from algorithms.rft.compression.rft_binary_pack import pack_container, unpack_container
    return pack_container, unpack_container

def _import_ans():
    from algorithms.rft.compression.ans import ANSCoder
    return ANSCoder

def _import_native():
    native_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))),
        'src', 'rftmw_native', 'build',
    )
    if os.path.isdir(native_path) and native_path not in sys.path:
        sys.path.insert(0, native_path)
    import rftmw_native
    return rftmw_native


_SCHEDULER = None

def _get_scheduler():
    global _SCHEDULER
    if _SCHEDULER is None:
        UnifiedTransformScheduler, _ = _import_scheduler()
        _SCHEDULER = UnifiedTransformScheduler(prefer_native=False)
    return _SCHEDULER


_MAGIC     = b'RFTC'
_PATH_RFT  = 0x00
_PATH_INT8 = 0x01


def _encode_header(path_byte: int, shape: tuple, abs_max: float) -> bytes:
    buf = io.BytesIO()
    buf.write(_MAGIC)
    buf.write(struct.pack('B', path_byte))
    buf.write(struct.pack('<I', len(shape)))
    for d in shape:
        buf.write(struct.pack('<I', int(d)))
    buf.write(struct.pack('<d', abs_max))
    return buf.getvalue()


def _decode_header(data: bytes):
    buf = io.BytesIO(data)
    magic = buf.read(4)
    if magic != _MAGIC:
        raise ValueError(f'Bad magic {magic!r} -- not an rft_compress blob')
    path_byte, = struct.unpack('B', buf.read(1))
    ndim,      = struct.unpack('<I', buf.read(4))
    shape      = tuple(struct.unpack('<I', buf.read(4))[0] for _ in range(ndim))
    abs_max,   = struct.unpack('<d', buf.read(8))
    payload    = data[buf.tell():]
    return path_byte, shape, abs_max, payload


_TRANSFORM_TO_VARIANT = {
    "dct":              "dct",
    "fft":              "h3_cascade",
    "rft_golden":       "op_rft_golden",
    "rft_fibonacci":    "op_rft_fibonacci",
    "rft_harmonic":     "op_rft_harmonic",
    "rft_geometric":    "op_rft_geometric",
    "rft_beating":      "op_rft_beating",
    "rft_phyllotaxis":  "op_rft_phyllotaxis",
    "arft":             "adaptive_phi",
}


def _make_codec(variant_str: str, n: int, prune_threshold: float = 0.05):
    _MODE_MAP = {
        "op_rft_golden":      "legacy",
        "fh5_entropy":        "fh5_entropy",
        "h6_dictionary":      "h6_dictionary",
        "h3_cascade":         "h3_cascade",
        "dct":                "legacy",
        "op_rft_fibonacci":   "legacy",
        "op_rft_harmonic":    "legacy",
        "op_rft_geometric":   "legacy",
        "op_rft_beating":     "legacy",
        "op_rft_phyllotaxis": "legacy",
        "adaptive_phi":       "legacy",
    }
    mode = _MODE_MAP.get(variant_str, "legacy")
    RFTHybridCodec = _import_hybrid_codec()
    if mode == "legacy":
        return RFTHybridCodec(mode=mode, prune_threshold=prune_threshold)
    return RFTHybridCodec(mode=mode)


def compress(
    tensor: np.ndarray,
    quality: str = 'balanced',
    mse_budget: float = 1e-4,
    use_ans: bool = True,
    rd_step_size: float = 0.05,
) -> bytes:
    original_shape = tensor.shape
    original_dtype = tensor.dtype
    flat           = tensor.ravel().astype(np.float64)
    n              = len(flat)

    scheduler = _get_scheduler()
    backend   = scheduler.select_backend(n, require_accuracy=True)

    classify_signal, TransformType = _import_routing()
    sig_type, _ = classify_signal(flat)
    variant      = sig_type.value
    variant_str  = _TRANSFORM_TO_VARIANT.get(variant, 'h3_cascade')

    calculate_rd_point, estimate_bitrate, _ = _import_entropy()

    def rft_fwd(x): return scheduler.forward(x.astype(np.complex128), variant=variant_str, backend=backend).real
    def rft_inv(X): return scheduler.inverse(X.astype(np.complex128), variant=variant_str, backend=backend).real

    coeffs_full = None
    sparse_route = None
    if getattr(backend, "value", "") == "cpp":
        try:
            native = _import_native()
            concentration = native.analyze_signal_concentration(flat.astype(np.float64), 0.90)
            if concentration.get('use_sparse_route'):
                engine = native.RFTMWEngine(n)
                coeffs_full = engine.forward_sparse(flat.astype(np.float64), int(concentration['top_k']))
                sparse_route = {
                    'mode': 'native-iht',
                    'top_k': int(concentration['top_k']),
                    'top_k_energy_ratio': float(concentration['top_k_energy_ratio']),
                    'coherence_proxy': float(concentration['coherence_proxy']),
                }
        except Exception:
            coeffs_full = None

    if coeffs_full is None:
        coeffs_full = scheduler.forward(flat.astype(np.complex128), variant=variant_str, backend=backend)

    bpp_rft, mse_rft, _, _ = calculate_rd_point(flat, rft_fwd, rft_inv, step_size=rd_step_size, precomputed_coeffs=coeffs_full.real)

    abs_max   = float(np.max(np.abs(flat))) + 1e-9
    int8_syms = np.clip((flat / abs_max) * 127, -127, 127).astype(np.int8)
    bpp_int8  = estimate_bitrate(int8_syms.astype(np.float64)) / n

    use_rft = (bpp_rft < bpp_int8) and (mse_rft <= mse_budget)

    if use_rft:
        prune_threshold = rd_step_size * abs_max
        codec     = _make_codec(variant_str, n, prune_threshold=prune_threshold)
        container = codec.encode(flat, precomputed_coeffs=coeffs_full)
        container['variant'] = variant_str
        if sparse_route is not None:
            container['sparse_route'] = sparse_route
        if mse_rft > mse_budget * 0.5:
            container = _apply_hybrid_residual(container, flat, rft_inv)
        ctype = container.get("type", "")
        if ctype == "rft_vertex_tensor_container":
            pack_container, _ = _import_pack()
            raw = pack_container(container)
            if use_ans:
                try:
                    payload = _import_ans()().encode(raw)
                except Exception:
                    payload = raw
            else:
                payload = raw
        else:
            payload = zlib.compress(json.dumps(container, separators=(",", ":")).encode("utf-8"), level=6)
        header = _encode_header(_PATH_RFT, original_shape, 0.0)
        return header + payload
    else:
        compressed = zlib.compress(int8_syms.tobytes(), level=9)
        header     = _encode_header(_PATH_INT8, original_shape, abs_max)
        return header + compressed


def decompress(blob: bytes, shape=None, dtype=None) -> np.ndarray:
    path_byte, stored_shape, abs_max, payload = _decode_header(blob)
    out_shape = shape if shape is not None else stored_shape
    out_dtype = dtype if dtype is not None else np.float64

    if path_byte == _PATH_RFT:
        if payload[:4] == b'RFTB':
            try:
                raw = _import_ans()().decode(payload)
            except Exception:
                raw = payload
            _, unpack_container = _import_pack()
            container   = unpack_container(raw)
            scheduler   = _get_scheduler()
            variant_str = str(container.get('variant', 'h3_cascade'))
            backend     = scheduler.select_backend(int(container.get('total_length', 1)), require_accuracy=True)
            chunks = []
            for chunk in container['chunks']:
                vertices = chunk.get('vertices', [])
                if vertices:
                    rft_size = chunk['rft_size']
                    X = np.zeros(rft_size, dtype=np.complex128)
                    for v in vertices:
                        X[v['idx']] = v['A'] * np.exp(1j * v['phi'])
                    seg = scheduler.inverse(X, variant=variant_str, backend=backend)
                    chunks.append(seg.real)
            flat = np.concatenate(chunks) if chunks else np.zeros(1)
            return flat[:int(np.prod(out_shape))].reshape(out_shape).astype(out_dtype)
        else:
            container   = json.loads(zlib.decompress(payload).decode("utf-8"))
            mode        = container.get("mode", "legacy")
            variant_str = container.get("variant")
            codec       = _import_hybrid_codec()(mode=mode)
            inv_func    = None
            if variant_str:
                _sched   = _get_scheduler()
                _n       = container.get("total_coeff", int(np.prod(out_shape)))
                _backend = _sched.select_backend(_n, require_accuracy=True)
                def inv_func(X, _s=_sched, _v=variant_str, _b=_backend):
                    return _s.inverse(X.astype(np.complex128), variant=_v, backend=_b).real
            flat = codec.decode(container, inverse_func=inv_func).ravel().astype(np.float64)
            return flat[:int(np.prod(out_shape))].reshape(out_shape).astype(out_dtype)
    elif path_byte == _PATH_INT8:
        raw_bytes = zlib.decompress(payload)
        int8_arr  = np.frombuffer(raw_bytes, dtype=np.int8).copy()
        flat_f64  = int8_arr.astype(np.float64) / 127.0 * abs_max
        return flat_f64[:int(np.prod(out_shape))].reshape(out_shape).astype(out_dtype)
    else:
        raise ValueError(f'Unknown path byte 0x{path_byte:02x}')


def _apply_hybrid_residual(container: dict, original: np.ndarray, rft_inv) -> dict:
    coarse_chunks = []
    for chunk in container.get('chunks', []):
        vertices = chunk.get('vertices', [])
        if vertices:
            rft_size = chunk['rft_size']
            X = np.zeros(rft_size, dtype=np.complex128)
            for v in vertices:
                X[v['idx']] = v['A'] * np.exp(1j * v['phi'])
            seg = rft_inv(X)
            coarse_chunks.append(seg.real)
    if coarse_chunks:
        coarse   = np.concatenate(coarse_chunks)[:len(original)]
        residual = (original - coarse).astype(np.float32)
        container['residual_f16'] = residual.astype(np.float16).tobytes().hex()
    return container
