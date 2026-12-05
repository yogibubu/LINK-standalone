"""Installed-profile smoke: typed settings, canonical alias identity and offscreen Qt."""

from importlib import import_module
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
import unittest


class InstalledProfileSmoke(unittest.TestCase):
    def test_canonical_typed_api(self):
        root = Path(__file__).resolve().parent
        record = json.loads((root / "source-manifest.json").read_text())
        api = import_module(record["module"])
        self.assertFalse(Path(api.__file__).resolve().is_relative_to(root / "src"))
        self.assertEqual(api.QMScanBackend(name="pyscf").charge, 0)
        self.assertEqual(api.QMScanBackend(name="et").multiplicity, 1)
        self.assertGreater(api.OptimizerSettings().max_steps, 0)
        for name, target in record["canonical_exports"].items():
            module, symbol = target.split(":")
            owner = import_module(module)
            self.assertFalse(Path(owner.__file__).resolve().is_relative_to(root / "source"))
            self.assertIs(getattr(api, name), getattr(owner, symbol))

    def test_ts_offscreen_qt(self):
        root = Path(__file__).resolve().parent
        record = json.loads((root / "source-manifest.json").read_text())
        if record["profile"] != "ts":
            self.skipTest("Qt belongs to the full TS profile")
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        with tempfile.TemporaryDirectory(prefix="link-ts-smoke-") as directory:
            subprocess.run([sys.executable, "-I", "-m", "matrix_cli", "--help"],
                           cwd=directory, check=True, timeout=120)
            subprocess.run([sys.executable, "-I", "-m", "matrix_gui.app", "--smoke-test",
                            "--workdir", directory], cwd=directory, check=True, timeout=120)


if __name__ == "__main__":
    unittest.main()
