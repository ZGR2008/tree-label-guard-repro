"""Recount the paired prediction disagreements in an extracted Online Resource 2."""

import csv
import gzip
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
PAIR = ROOT / "paired_seed_disagreement"


def require(test, message):
    if not test:
        raise ValueError(message)


def rows(file):
    with gzip.open(file, "rt", encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def key(row):
    return (row["task"].replace("WiFi", "Wireless"), int(row["split_seed"]),
            int(row["tree_seed"]), int(row["query_id"]))


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def check():
    original = {}
    for r in rows(ROOT / "seed_sensitivity/unscored_predictions.csv.gz"):
        k = key(r)
        require(k not in original, "Duplicated S5 prediction")
        original[k] = (r["official"], r["guard"])
    with ZipFile(ROOT / "historical/ESM_2.zip") as previous:
        data = csv.DictReader(io.StringIO(previous.read("native/paired_predictions.csv").decode("utf-8-sig")))
        old = {(r["task"], int(r["seed"]), 20261123, int(r["row_id"])): (r["A"], r["B"]) for r in data}
    primary, glass, baseline = set(), set(), set()
    for r in rows(PAIR / "primary_predictions.csv.gz"):
        k = key(r)
        require(k not in primary and original[k] == (r["official"], r["guarded"]), "Primary S5 mismatch")
        primary.add(k)
    require(primary == {k for k in original if k[0] != "Glass"}, "Incomplete primary S5 ID set")
    for r in rows(PAIR / "aux_predictions.csv.gz"):
        k = key(r)
        predictions = (r["official"], r["guarded"])
        if k in original:
            require(original[k] == predictions, "Auxiliary S5 prediction mismatch")
            glass.add(k)
        if k[2] == 20261123:
            require(old[k] == predictions, "Historical prediction mismatch")
            baseline.add(k)
    require(glass == {k for k in original if k[0] == "Glass"} and baseline == set(old), "Incomplete historical IDs")
    outputs = ("pair_counts.csv", "split_summary.csv", "task_summary.csv")
    with tempfile.TemporaryDirectory() as temporary:
        working = Path(temporary)
        for name in ("compute_pairs.py", "primary_predictions.csv.gz", "aux_predictions.csv.gz",
                     "protocol.md", "protocol_seal.json"):
            shutil.copyfile(PAIR / name, working / name)
        subprocess.run([sys.executable, "-B", "-X", "utf8", str(working / "compute_pairs.py")],
                       check=True, capture_output=True, encoding="utf-8")
        for name in outputs:
            require(digest(working / name) == digest(PAIR / name), f"Different recomputed table: {name}")
    with (PAIR / outputs[0]).open(encoding="utf-8-sig", newline="") as fp:
        pairs = list(csv.DictReader(fp))
    n_groups = [sum(r["comparison"] == k for r in pairs) for k in ("a","b")]
    require(n_groups == [230,460], "Unexpected number of comparisons")
    return {"status":"PASS", "primary_query_rows":len(primary), "historical_query_rows":len(baseline),
            "historical_Glass_five_seed_rows":len(glass), "same_seed":n_groups[0],
            "between_seed":n_groups[1], "recalculated_csvs":list(outputs)}


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
