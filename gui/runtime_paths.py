"""Separate bundled read-only resources from writable user files."""
from pathlib import Path
import os
import sys


def resource_directory(source_root):
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(source_root).resolve()


def workspace_directory(source_root):
    if not getattr(sys, "frozen", False):
        return Path(source_root).resolve()
    base = os.environ.get("LOCALAPPDATA") or str(Path.home())
    return Path(base) / "SWRC_Fit"


def prepare_workspace(root):
    for folder in ("data", "projects", "outputs", "logs"):
        (Path(root) / folder).mkdir(parents=True, exist_ok=True)
