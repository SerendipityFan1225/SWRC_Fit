"""SWRC 模型库。"""

from .registry import registry
from .vg4 import VG4Model
from .vg5 import VG5Model
from .bc import BCModel

registry.register(VG4Model())
registry.register(VG5Model())
registry.register(BCModel())