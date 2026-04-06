# SPDX-License-Identifier: LicenseRef-SPX-Proprietary
# Copyright (C) 2025 Luis M. Minier / quantoniumos
# USPTO Application 19/169,399

"""quantonium_ai.compression

RFT-powered compression for LLM weights and KV-cache.
Primary interface: RFTMWMemoryLayer.

Quick start::

    from quantonium_ai.compression import RFTMWMemoryLayer
    mem = RFTMWMemoryLayer()
    mem.ingest_model(hf_model)
    mem.print_report()
"""

from quantonium_ai.compression.rftmw_memory import (
    RFTMWMemoryLayer,
    CompressionMethod,
    TensorSlot,
    KVCacheSlot,
    MemoryReport,
)

__all__ = [
    "RFTMWMemoryLayer",
    "CompressionMethod",
    "TensorSlot",
    "KVCacheSlot",
    "MemoryReport",
]
