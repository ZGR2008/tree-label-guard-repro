"""Shared paths for the seven authorized, previously seen tasks only."""
import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
OUT = Path(os.environ.get("PUREGUARD_OUT", BASE / "run")).resolve()
REFERENCE = ROOT / "reference_assets"
BANK = Path(os.environ.get("SEMICART_BANKNOTE_REFERENCE", REFERENCE / "banknote")).resolve()
EXT = Path(os.environ.get("SEMICART_BENCHMARK_REFERENCE", REFERENCE / "benchmarks")).resolve()
PROS = Path(os.environ.get("SEMICART_EVENT_REFERENCE", REFERENCE / "events")).resolve()
WHEEL = BANK / "sources" / "semicart-1.0.0-py3-none-any.whl"
TASKS = ["Banknote", "WDBC", "QSAR", "Glass", "Ionosphere", "Seeds", "Wine"]
EXT_TASKS = {"WDBC", "QSAR", "Glass"}
BACKENDS = ("factory", "control", "guard")
FIELDS = ("children_left", "children_right", "feature", "threshold", "impurity", "n_node_samples", "weighted_n_node_samples", "value", "missing_go_to_left")

def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def readj(path):
    return json.loads(path.read_text(encoding="utf8"))

def savej(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)

def readcsv(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))

def writecsv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        out.writeheader()
        out.writerows(rows)

def all_units():
    for task in TASKS:
        for seed in ([20261123] if task == "Banknote" else range(20261124, 20261129)):
            yield task, seed

def key(task, seed):
    return f"{task}_{seed}"

def paths(task, seed):
    if task == "Banknote":
        root = BANK / "run" / "inputs"
        ref = BANK / "mechanism_v2" / "run" / "blind"
        return dict(train=root/"train.csv", query=root/"check_features.csv", archive_pred=ref/"predictions.csv",
                    archive_weight=ref/"actual_weights.npz", members=BANK/"run"/"members.csv")
    if task in EXT_TASKS:
        parent = EXT / "run"; p=parent/"inputs"/task/str(seed); ref=parent/"blind"/task/str(seed)
        return dict(train=p/"train.csv", query=p/"query.csv", members=p/"members.csv",
                    archive_pred=ref/"predictions.csv", archive_weight=ref/"weights.csv",
                    archive_tree=ref/"branch_snapshot.npz")
    k = key(task, seed)
    p=PROS/"run"/"inputs"/k; ref=PROS/"run"/"native"/k/"attempt_01"
    return dict(train=p/"train.csv", query=p/"query.csv", members=p/"members.csv",
                archive_pred=ref/"predictions.csv", archive_weight=ref/"input.npz", archive_tree=ref/"tree.npz")

def source_truth(task, seed):
    if task == "Banknote":
        return BANK/"run"/"scoring_inputs"/"check_labels.csv"
    if task in EXT_TASKS:
        return EXT/"run"/"keys"/task/str(seed)/"truth.csv"
    return PROS/"run"/"results"/"all_native_scored.csv"

def protect(allowed):
    """Fit workers may only read their own designated older scientific data files."""
    import sys
    allowed = {p.resolve() for p in allowed}
    history = (BANK, EXT, PROS)
    def audit(event, args):
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            p = Path(os.path.abspath(os.fsdecode(args[0])))
            if any(p.is_relative_to(root) for root in history) and p not in allowed:
                raise PermissionError("Undeclared historical input: " + str(p))
    sys.addaudithook(audit)

def admit():
    lock=readj(BASE/"protocol_lock.json")
    assert sha(BASE/"protocol.md") == lock["protocol_sha256"]
    manifest={}
    for t,s in all_units():
        p=paths(t,s)
        tr=readcsv(p["train"]); q=readcsv(p["query"])
        ids = lambda a: [int(v["row_id"]) for v in a]
        a,b=ids(tr),ids(q)
        assert a==sorted(set(a)) and b==sorted(set(b)) and not set(a)&set(b)
        assert list(tr[0])[:-1]==list(q[0]) and list(q[0])[-1] not in ("class","label")
        assert b==ids(readcsv(p["archive_pred"]))
        manifest[key(t,s)]={"N":len(a),"M":len(b),"features":list(q[0])[1:],
                     "sources":{label:{"path":file.relative_to(ROOT).as_posix(),"sha256":sha(file)} for label,file in p.items()}}
    assert len(manifest)==31 and sum(v["M"] for v in manifest.values())==7126
    savej(OUT/"inputs.json",{"time":now(),"protocol_sha256":lock["protocol_sha256"],"units":manifest,"wheel":sha(WHEEL)})

if __name__ == "__main__":
    admit()
