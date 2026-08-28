# __init__.py
try:
    import torch
except ImportError:
    raise ImportError("connect4_core requires PyTorch!")

from ._C import *