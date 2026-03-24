# SPDX-License-Identifier: LicenseRef-SPX-Proprietary
# Copyright (C) 2025 Luis M. Minier / quantoniumos
# This file is governed by LICENSE-SPX-PROPRIETARY.md.
# Commercial use requires a separate written patent license from Luis M. Minier.
# Patent pending: USPTO Application 19/169,399
"""QuantoniumOS Engine Package - RFT Middleware and core computation engines"""
from .RFTMW import MiddlewareTransformEngine
from .rftmw_memory import RFTMWMemoryLayer

__all__ = ['MiddlewareTransformEngine', 'RFTMWMemoryLayer']
