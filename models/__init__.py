"""SWRC 模型库。"""

from .registry import registry
from .vg4 import VG4Model
from .vg5 import VG5Model
from .bc import BCModel
from .gardner import GardnerModel
from .kosugi import KosugiModel
from .fx import FXModel
from .tw import TWModel
from .rn import RNModel
from .durner import DurnerModel
from .seki import SekiModel

registry.register(VG4Model())
registry.register(VG5Model())
registry.register(BCModel())
registry.register(GardnerModel())
registry.register(KosugiModel())
registry.register(FXModel())
registry.register(TWModel())
registry.register(RNModel())
registry.register(DurnerModel())
registry.register(SekiModel())