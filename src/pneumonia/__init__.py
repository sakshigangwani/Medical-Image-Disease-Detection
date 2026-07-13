"""Pneumonia detection from chest X-rays with transfer learning + Grad-CAM.

Research demonstration only. NOT a medical device; not for clinical use.
"""
from .config import load_config, to_container

__version__ = "0.1.0"
__all__ = ["load_config", "to_container"]
