# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025 Luis M. Minier / quantoniumos
"""Algorithm package root (RFT, compression, crypto)."""

import os as _os
import sys as _sys

# FIX: Windows Python 3.8+ no longer searches PATH for DLLs.
# Inject System32 and the venv/Python executable directory NOW,
# before any C++ extension (.pyd) is imported anywhere in this package.
if _sys.platform == 'win32':
    for _dll_dir in [
        _os.path.join(_os.environ.get('SystemRoot', r'C:\Windows'), 'System32'),
        _os.path.dirname(_sys.executable),
        _os.path.join(_os.path.dirname(_sys.executable), 'Library', 'bin'),
    ]:
        if hasattr(_os, 'add_dll_directory') and _os.path.isdir(_dll_dir):
            try:
                _os.add_dll_directory(_dll_dir)
            except OSError:
                pass
