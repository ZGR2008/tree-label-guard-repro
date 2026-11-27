"""Route exactly one native tree backend before the first sklearn.tree import."""
import hashlib
import importlib
import importlib.abc
import importlib.util
import json
from pathlib import Path
import sys
import sysconfig

BASE = Path(__file__).resolve().parent
NAME = "sklearn.tree._tree"

class NativeTreeFinder(importlib.abc.MetaPathFinder):
    def __init__(self, path):
        self.path = path

    def find_spec(self, fullname, path=None, target=None):
        if fullname == NAME:
            return importlib.util.spec_from_file_location(fullname, self.path)
        return None

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def activate(kind):
    """Return the actual loaded extension path and SHA, in a dedicated process."""
    if kind not in {"factory", "control", "guard", "audit"}:
        raise ValueError(kind)
    if NAME in sys.modules or "sklearn.tree" in sys.modules:
        raise RuntimeError("Choose a backend before importing sklearn.tree")
    finder = None
    if kind != "factory":
        path = BASE / kind / ("_tree" + sysconfig.get_config_var("EXT_SUFFIX"))
        expected = json.loads((path.parent / "build_success.json").read_text(encoding="utf8"))["pyd_sha256"]
        assert path.exists() and sha(path) == expected
        finder = NativeTreeFinder(path)
        sys.meta_path.insert(0, finder)
    try:
        module = importlib.import_module(NAME)
    finally:
        if finder is not None:
            sys.meta_path.remove(finder)
    loaded = Path(module.__file__).resolve()
    if kind != "factory":
        assert loaded == path.resolve()
    else:
        import sklearn
        assert loaded.parent == Path(sklearn.__file__).resolve().parent / "tree"
    return {"kind":kind,"module":NAME,"path":str(loaded),"sha256":sha(loaded)}
