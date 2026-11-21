"""SWRC 模型库。"""

from .registry import registry
from .vg4 import VG4Model

registry.register(VG4Model())