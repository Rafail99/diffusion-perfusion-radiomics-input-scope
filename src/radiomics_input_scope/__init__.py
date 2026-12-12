"""Radiomic input scope for distinguishing tumor-positive disease from treatment-related change.

Importing the package limits BLAS/OpenMP to one thread per process, so that parallel workers do not
oversubscribe the CPU. It must therefore be imported before numpy.
"""
import os

for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                  "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

__version__ = "1.0.0"
