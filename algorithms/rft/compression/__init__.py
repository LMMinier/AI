# SPDX-License-Identifier: LicenseRef-QuantoniumOS-Claims-NC
# Copyright (C) 2026 Luis M. Minier / quantoniumos
# This file is listed in CLAIMS_PRACTICING_FILES.txt and is licensed
# under LICENSE-CLAIMS-NC.md (research/education only). Commercial
# rights require a separate patent license from the author.

import os as _os
import sys as _sys

# FIX: on Windows, add System32 to the DLL search path so that
# rftmw_native.cp312-win_amd64.pyd can resolve its runtime dependencies
# (e.g. MSVCP140.dll, VCRUNTIME140.dll) regardless of how the package
# is imported.
if _sys.platform == 'win32':
    _system32 = _os.path.join(_os.environ.get('SystemRoot', r'C:\Windows'), 'System32')
    if hasattr(_os, 'add_dll_directory') and _os.path.isdir(_system32):
        try:
            _os.add_dll_directory(_system32)
        except OSError:
            pass
