import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock
from gui.runtime_paths import resource_directory, workspace_directory, prepare_workspace


class RuntimePathTests(TestCase):
    def test_source_mode(self):
        with TemporaryDirectory() as tmp, mock.patch.object(sys,"frozen",False,create=True):
            root=Path(tmp).resolve()
            self.assertEqual(resource_directory(root),root)
            self.assertEqual(workspace_directory(root),root)

    def test_frozen_separates_writable_data(self):
        with TemporaryDirectory() as tmp, mock.patch.object(sys,"frozen",True,create=True), \
             mock.patch.object(sys,"_MEIPASS",str(Path(tmp)/"bundle"),create=True), \
             mock.patch.dict(os.environ,{"LOCALAPPDATA":str(Path(tmp)/"appdata")}):
            self.assertEqual(resource_directory(tmp),Path(tmp)/"bundle")
            root=workspace_directory(tmp)
            self.assertEqual(root,Path(tmp)/"appdata"/"SWRC_Fit")
            prepare_workspace(root)
            for name in ("data","projects","outputs","logs"):
                self.assertTrue((root/name).is_dir())
