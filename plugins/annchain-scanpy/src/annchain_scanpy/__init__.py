"""Scanpy-like steps for annchain: ``scanpy:add_normalized``, ``scanpy:add_pca``, ``scanpy:add_zscore``, ``scanpy:add_whitening``."""

from annchain_scanpy._fitted import add_pca, add_whitening, add_zscore
from annchain_scanpy._normalize import add_normalized

__all__ = ["add_normalized", "add_pca", "add_whitening", "add_zscore"]
