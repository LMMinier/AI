# SPDX-License-Identifier: LicenseRef-QuantoniumOS-Claims-NC
# Copyright (C) 2026 Luis M. Minier / quantoniumos
# This file is listed in CLAIMS_PRACTICING_FILES.txt and is licensed
# under LICENSE-CLAIMS-NC.md (research/education only). Commercial
# rights require a separate patent license from the author.
"""Domain fine-tuner stub to keep the chatbox UI self-contained."""


class QuantumDomainFineTuner:
    """No-op domain tuner that keeps metadata consistent."""

    def tune_domain(self, domain_name: str) -> str:
        return domain_name or "general"
