"""Native loading and search-ledger routines for the fixed sensitivity analysis."""

import hashlib
import importlib
import importlib.abc
import importlib.metadata
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np


MODULE = "sklearn.tree._tree"
EPS = 2.0**-52
FIELDS = (
    "children_left", "children_right", "feature", "threshold", "impurity",
    "n_node_samples", "weighted_n_node_samples", "value", "missing_go_to_left",
)
THREAD_ENV = {
    "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1",
}


class NativeTreeFinder(importlib.abc.MetaPathFinder):
    def __init__(self, path):
        self.path = path

    def find_spec(self, fullname, path=None, target=None):
        if fullname == MODULE:
            return importlib.util.spec_from_file_location(fullname, self.path)
        return None


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def initialize_worker(backend, cpu, guard_path, guard_sha256, official_sha256):
    import psutil

    if MODULE in sys.modules or "sklearn.tree" in sys.modules:
        raise RuntimeError("Choose a native backend before importing sklearn.tree.")
    if any(os.environ.get(k) != v for k, v in THREAD_ENV.items()):
        raise RuntimeError("The fit controller must initialize the worker environment.")
    process = psutil.Process()
    if cpu not in process.cpu_affinity():
        raise RuntimeError(f"Requested logical CPU {cpu} is outside {process.cpu_affinity()}.")
    process.cpu_affinity([cpu])
    assert process.cpu_affinity() == [cpu]

    finder = None
    if backend == "guard":
        assert sha(guard_path) == guard_sha256, guard_path
        finder = NativeTreeFinder(guard_path)
        sys.meta_path.insert(0, finder)
    try:
        module = importlib.import_module(MODULE)
    finally:
        if finder is not None:
            sys.meta_path.remove(finder)
    import sklearn
    from sklearn.tree import DecisionTreeClassifier

    assert sklearn.__version__ == "1.7.2"
    loaded = Path(module.__file__).resolve()
    expected = guard_sha256
    if backend == "official":
        assert loaded.parent == Path(sklearn.__file__).resolve().parent / "tree"
        expected = official_sha256
    else:
        assert loaded == guard_path
    digest = sha(loaded)
    assert digest == expected, (backend, digest, expected)
    versions = {p: importlib.metadata.version(p) for p in
                ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl", "psutil")}
    return DecisionTreeClassifier, process, {"module": MODULE, "sha256": digest}, versions


def threads_checked():
    from threadpoolctl import threadpool_info

    pools = threadpool_info()
    if not pools or any(pool["num_threads"] != 1 for pool in pools):
        raise RuntimeError(f"Expected single-thread numerical libraries, observed {pools}.")
    return pools



def byte_identical(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes(order="C") == b.tobytes(order="C")


def tree_snapshot(np, estimator, fields):
    tree = estimator.tree_
    state = tree.__getstate__()
    snapshot = {"B1_" + field: np.asarray(getattr(tree, field)).copy() for field in fields}
    snapshot["B1_classes"] = np.asarray(estimator.classes_).copy()
    snapshot["state_nodes_raw_bytes"] = state["nodes"].view(np.uint8).copy()
    snapshot["state_values"] = state["values"].copy()
    snapshot["state_max_depth"] = np.asarray(state["max_depth"], dtype=np.int64)
    snapshot["state_node_count"] = np.asarray(state["node_count"], dtype=np.int64)
    node_dtype = state["nodes"].dtype
    layout = {"node_dtype": node_dtype.descr, "itemsize": node_dtype.itemsize,
              "nodes_shape": state["nodes"].shape, "values_shape": state["values"].shape,
              "fields": [{"name": f, "offset": offset, "size": field_dtype.itemsize, "dtype": field_dtype.str}
                         for f, (field_dtype, offset) in node_dtype.fields.items()]}
    return snapshot, layout


def fp(m):
    return hashlib.sha256(np.asarray(sorted(m),dtype="<i8").tobytes()).hexdigest()


def native_records(z,expr,x,ids,y,w,guard):
    def s(f):return z[expr+"_"+f]
    left,right,features,thr=(s(f) for f in ("children_left","children_right","feature","threshold"))
    classes=s("classes"); values=s("value"); imp=s("impurity")
    records={}
    stack=[("",0,np.arange(len(ids)))]
    while stack:
        p,j,ix=stack.pop(); train_ids=ids[ix]
        valid=np.isfinite(w[ix]).all() and (w[ix]>=0).all()
        support=np.unique(y[ix][w[ix]>0])
        pure=bool(valid and len(support)==1)
        v=float(imp[j]); cat=int(classes[np.argmax(values[j,0])])
        other=(len(p)<2147483647 and len(ix)>=2 and s("weighted_n_node_samples")[j]>=0)
        eligible=bool(other and v>EPS)
        blocked=bool(guard and eligible and pure)
        searched=eligible and not blocked
        assert len(ix)==s("n_node_samples")[j]
        f=int(features[j]); t=float(thr[j]); actual_split=left[j]>=0
        assert actual_split==(f>=0) and (not actual_split or searched)
        if pure:assert cat==int(support[0])
        record={"path":p,"node":int(j),"members_sha":fp(train_ids),"members":train_ids.tolist(),"N":len(ix),
                "class":cat,"pure":int(pure),"weight_hex":float(s("weighted_n_node_samples")[j]).hex(),
                "raw_gini_hex":v.hex(),"epsilon_hex":EPS.hex(),"other_gate":int(other),"old_would_search":int(eligible),
                "guard_intercept":int(blocked),"searched":int(searched),"anomalous_search":int(pure and searched),
                "actual_split":int(actual_split),"feature":f,"threshold_hex":t.hex()}
        records[p]=record
        if actual_split:
            direction=x[ix,f].astype(np.float32).astype(float)<=t
            assert direction.any() and not direction.all()
            stack.extend([(p+"R",int(right[j]),ix[~direction]),(p+"L",int(left[j]),ix[direction])])
    return records
