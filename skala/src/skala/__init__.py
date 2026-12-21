# SPDX-License-Identifier: MIT

"""
Skala: Accurate and scalable exchange-correlation with deep learning.

This package provides deep learning-based exchange-correlation functionals
for density functional theory calculations, with integration to PySCF.
"""

import os
from importlib.metadata import PackageNotFoundError, version

# Preserve fusion-enabled numerics when Triton 3.10 changes the default.
# TODO: Evaluate disabling fusion after checking numerical accuracy and performance.
# https://github.com/triton-lang/triton/releases/tag/v3.9.0
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

try:
    __version__ = version("skala")
except PackageNotFoundError:
    __version__ = "0+unknown"
