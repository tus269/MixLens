"""Load scripts/prepare_data.py as a module for tests."""
import importlib.util
import pathlib

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "prepare_data.py"
_spec = importlib.util.spec_from_file_location("prepare_data", _path)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)
