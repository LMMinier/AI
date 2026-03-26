# SPDX-License-Identifier: LicenseRef-QuantoniumOS-Claims-NC
# Copyright (C) 2026 Luis M. Minier / quantoniumos
# This file is listed in CLAIMS_PRACTICING_FILES.txt and is licensed
# under LICENSE-CLAIMS-NC.md (research/education only). Commercial
# rights require a separate patent license from the author.

import os as _os
import sys as _sys

# FIX: Windows Python 3.8+ DLL search path fix.
# Must run before rftmw_native.cp312-win_amd64.pyd is imported.
# Applied at this level as the final safety net for direct imports
# of algorithms.rft.compression.* without going through parent packages.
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
