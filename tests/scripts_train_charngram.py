"""Load scripts/train_charngram.py as a module for tests (scripts/ is not a package)."""
import importlib.util
import pathlib

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "train_charngram.py"
_spec = importlib.util.spec_from_file_location("train_charngram", _path)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
main = _mod.main
