"""Verify the prospective tables and retained historical evidence offline."""

from collections import Counter, defaultdict
import csv
from datetime import datetime
from fractions import Fraction
from hashlib import sha256
from itertools import permutations
import json
import math
from pathlib import Path, PurePosixPath
from statistics import mean, median
import sys
from zipfile import ZipFile

sys.dont_write_bytecode = True
from verify_glass_local import check_glass_record, run_original
from guard_evaluation.tools.released_sources import parse_member
from verify_public_provenance import match_frozen_digest, verify_member_lineage


BACKENDS = ("official", "control", "guard")
ENDPOINTS = ("full", "tree")
FLAGS = {"opp_A": ("official", "pure_opportunity"),
         "opp_B": ("guard", "pure_opportunity"),
         "pure_A": ("official", "residual_pure_search"),
         "stop_B": ("guard", "guard_intercept"),
         "residual_B": ("guard", "residual_pure_search"),
         "accepted_A": ("official", "accepted_split"),
         "accepted_B": ("guard", "accepted_split")}


def need(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def hash_file(path):
    h = sha256()
    with path.open("rb") as file:
        while block := file.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def as_flag(value):
    return str(value).lower() in {"1", "true"}


def unique(rows, fields):
    index = {tuple(r[key] for key in fields): r for r in rows}
    need(len(index) == len(rows), f"Repeated recorded key {fields}")
    return index


def member(root, relative):
    p = (root / relative).resolve()
    need(p.is_relative_to(root.resolve()), f"Invalid archive member path {relative!r}")
    return p


def check_archive_manifest(root):
    receipt = unique(load_csv(root / "MANIFEST.csv"), ("file",))
    observed = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    need({key[0] for key in receipt} == observed - {"MANIFEST.csv"}, "Archive membership differs from manifest")
    for (name,), row in receipt.items():
        p = member(root, name)
        need(p.stat().st_size == int(row["bytes"]) and hash_file(p) == row["sha256"], f"Archive hash mismatch for {name}")
    return len(receipt)


def read_predicted_and_observed(study, run, seal_digest):
    pred = unique(load_csv(run / "predictions.csv"), ("task", "seed", "query_id"))
    scored = unique(load_csv(study / "paired_predictions_scored.csv"), ("task", "seed", "query_id"))
    need(set(pred) == set(scored), "Scored rows differ from sealed prediction keys")
    labels = unique(load_csv(study / "labels_for_recount.csv"), ("task", "row_id"))
    frozen_score = load_json(study / "summary.json")
    need(frozen_score["prediction_seal_sha256"] == seal_digest, "Score cites a different blinded prediction seal")
    need(frozen_score["truth_sha256"] == hash_file(study / "labels_for_recount.csv"), "Score cites a different label table")
    for (task, seed, row_id), row in scored.items():
        original = pred[task, seed, row_id]
        need(all(original[arm] == row[arm] for arm in ("A", "control", "B")), f"Prediction mismatch in {task}/{seed}/{row_id}")
        need(labels[task, row_id]["label"] == row["truth"], f"Join mismatch in {task}/{seed}/{row_id}")
    return scored, labels


def check_group_allocation(study, scores):
    keys = unique(load_csv(study / "groups_for_recount.csv"), ("task", "row_id"))
    allocations = unique(load_csv(study / "allocations_for_recount.csv"), ("task", "seed", "row_id"))
    per_split = defaultdict(lambda: {"train": set(), "query": set()})
    for (task, seed, row_id), row in allocations.items():
        need((task, row_id) in keys and row["role"] in {"train", "query"}, "Invalid allocated row")
        per_split[task, seed][row["role"]].add(row_id)
    query_set = set()
    for (task, seed), parts in per_split.items():
        source_ids = {rid for t, rid in keys if t == task}
        need(parts["train"] and parts["query"] and
             parts["train"] & parts["query"] == set() and
             parts["train"] | parts["query"] == source_ids, f"Invalid allocation on {task}/{seed}")
        groups = [{keys[task, row_id]["group_sha256"] for row_id in parts[role]} for role in ("train", "query")]
        need(groups[0].isdisjoint(groups[1]), f"Feature group crossed split on {task}/{seed}")
        query_set.update((task, seed, row_id) for row_id in parts["query"])
    need(query_set == set(scores), "Query appearances do not cover the sealed allocation")
    return per_split


def check_source_members(study, labels, catalog):
    selected = load_json(study / "label_source_seal.json")["tasks"]
    groups = unique(load_csv(study / "groups_for_recount.csv"), ("task", "row_id"))
    need(set(selected) == set(catalog), "Selected source tasks differ from the catalog")
    for task, design in catalog.items():
        receipt = selected[task]
        path = study / "selected_source_members" / task / PurePosixPath(receipt["member"]).name
        need(hash_file(path) == receipt["member_sha256"], f"Source member digest changed for {task}")
        raw = parse_member(path.read_bytes(), task, design["d"])
        need(len(raw) == design["N"] and len({label for _, label, _ in raw}) == design["K"],
             f"Raw dimensions differ for {task}")
        for i, label, numeric_group in raw:
            need(labels[task, str(i)]["label"] == label and groups[task, str(i)]["group_sha256"] == numeric_group,
                 f"Raw source label or group differs for {task}/{i}")


def vector_payload(data):
    need(data[:6] == b"\x93NUMPY" and data[6] in {1, 2, 3}, "Unrecognised saved array format")
    width = 2 if data[6] == 1 else 4
    start = 8 + width
    start += int.from_bytes(data[8:start], "little")
    need(start <= len(data), "Saved array header is truncated")
    return data[:start], data[start:]


def check_native_identity(run, units):
    exact_storage = 0
    for r in units:
        directory = run / "native" / r["task"] / str(r["seed"])
        with ZipFile(directory / "official" / "tree.npz") as a, ZipFile(directory / "control" / "tree.npz") as c:
            names = set(a.namelist())
            raw_name = "state_nodes_raw_bytes.npy"
            need(raw_name in names and names == set(c.namelist()), "Stored tree member types differ")
            need(all(a.read(name) == c.read(name) for name in names - {raw_name}), "Meaningful tree arrays differ")
            header_a, bytes_a = vector_payload(a.read(raw_name))
            header_c, bytes_c = vector_payload(c.read(raw_name))
        need(header_a == header_c and len(bytes_a) == len(bytes_c), "Stored native node-array headers differ")
        layout = load_json(directory / "official" / "intake.json")["tree_layout"]
        used = {i for field in layout["fields"] for i in range(field["offset"], field["offset"] + field["size"])}
        offsets = {i % layout["itemsize"] for i, (x, y) in enumerate(zip(bytes_a, bytes_c)) if x != y}
        need(not offsets & used and r["official_control_bitwise"] is True, "Native node fields differ")
        need(r["node_storage"]["identical"] == (not offsets), "Stored padding summary disagrees")
        exact_storage += not offsets
        with ZipFile(directory / "official" / "predictions.npz") as a, ZipFile(directory / "control" / "predictions.npz") as c:
            names = set(a.namelist())
            need(names == set(c.namelist()) and all(a.read(name) == c.read(name) for name in names),
                 "Official and same-toolchain prediction arrays differ")
    return exact_storage


def accuracy(rows):
    all_ids = {(r["task"], r["seed"], r["query_id"]) for r in rows}
    a, b, c, switched = set(), set(), set(), set()
    for r in rows:
        identity = (r["task"], r["seed"], r["query_id"])
        if r["A"] == r["truth"]:
            a.add(identity)
        if r["B"] == r["truth"]:
            b.add(identity)
        if r["control"] == r["truth"]:
            c.add(identity)
        if r["A"] != r["B"]:
            switched.add(identity)
    return {"M": len(all_ids), "correct_A": len(a), "correct_B": len(b), "correct_C": len(c),
            "G": len(b - a), "H": len(a - b), "U": len(switched - a - b), "changed": len(switched)}


def delta(row):
    return Fraction(100 * (row["G"] - row["H"]), row["M"])


def exact_timing(run):
    rows = load_csv(run / "timings_raw.csv")
    indexed = unique(rows, ("task", "seed", "block", "rep", "backend"))
    splits = {(r["task"], r["seed"]) for r in rows}
    need(len(splits) == 15 and len(rows) == len(splits) * 54, "Unexpected number of native timings")
    result = {}
    for task, seed in sorted(splits):
        order_check = set()
        paired = defaultdict(list)
        for block in range(6):
            consecutive = set()
            for rep in range(3):
                records = {arm: indexed[task, seed, str(block), str(rep), arm] for arm in BACKENDS}
                need({int(p["order"]) for p in records.values()} == {0, 1, 2}, "Invalid backend order")
                need({p["endpoint_order"] for p in records.values()} ==
                     {"full/tree" if (block + rep) % 2 == 0 else "tree/full"}, "Invalid timing endpoint order")
                consecutive.add(tuple(sorted(BACKENDS, key=lambda arm: int(records[arm]["order"]))))
                for endpoint in ENDPOINTS:
                    elapsed = {arm: int(row[f"{endpoint}_ns"]) for arm, row in records.items()}
                    need(min(elapsed.values()) > 0, "Nonpositive timer result")
                    for comp in ("official", "control"):
                        paired[comp, endpoint].append(Fraction(100 * (elapsed["guard"] - elapsed[comp]), elapsed[comp]))
            need(len(consecutive) == 1, "Order changed within a timing block")
            order_check.update(consecutive)
        need(order_check == set(permutations(BACKENDS)), "Timing order was not permutation-balanced")
        for (comp, endpoint), values in paired.items():
            ordered = sorted(values)
            need(len(ordered) == 18, "Incomplete timing contrast")
            low = (3 * ordered[4] + ordered[5]) / 4
            high = (ordered[12] + 3 * ordered[13]) / 4
            result[task, seed, comp, endpoint] = (median(ordered), low, high, low <= 0 <= high)
    return result


def near(recorded, value):
    return math.isclose(float(recorded), float(value), rel_tol=1e-12, abs_tol=1e-10)


def verify_r5(root, verified_originals):
    study = root / "guard_evaluation" / "study"
    run = study / "run"
    lock = load_json(study / "protocol_lock.json")
    match_frozen_digest(root, member(study.parent, lock["file"]), lock["sha256"], verified_originals)
    catalog_path = study / "design_catalog.json"
    need(hash_file(catalog_path) == lock["catalog_sha256"], "Catalog hash changed")
    catalog = {r["task"]: r for r in load_json(catalog_path)}
    seal_path = run / "prediction_seal.json"
    seal = load_json(seal_path)
    need(seal["status"] == "SEALED" and seal["complete"] and not seal["scored"] and not seal["query_labels_opened"],
         "A complete blinded seal is required")
    for name, receipt in seal["files"].items():
        expected = receipt if isinstance(receipt, str) else receipt["sha256"]
        match_frozen_digest(root, member(run, name), expected, verified_originals)
    for name in ("group_seal", "input_seal", "environment", "protocol_lock"):
        lock_file = study / f"{name}.json"
        match_frozen_digest(root, lock_file, seal[f"{name}_sha256"], verified_originals)
        if name in ("group_seal", "input_seal"):
            for entry, expected in load_json(lock_file)["files"].items():
                need(hash_file(member(study.parent, entry)) == expected, f"Intake fingerprint differs for {entry}")
    for script, expected in seal["scripts"].items():
        match_frozen_digest(root, member(study.parent / "tools", script), expected, verified_originals)
    release_file = study / "score_release.json"
    release = load_json(release_file)
    scored_summary = load_json(study / "summary.json")
    need(release["status"] == "PASS" and release["unblinded"] is False and
         hash_file(release_file) == scored_summary["score_release_sha256"] and
         release["prediction_seal_sha256"] == scored_summary["prediction_seal_sha256"] ==
         hash_file(seal_path), "Scored results cite a different authorization")
    need(datetime.fromisoformat(seal["created_at_utc"]) <=
         datetime.fromisoformat(release["authorized_at_utc8"]) <=
         datetime.fromisoformat(scored_summary["first_scoring_read_utc8"]), "Scoring chronology does not follow authorization")
    scores, labels = read_predicted_and_observed(study, run, hash_file(seal_path))
    check_source_members(study, labels, catalog)
    allocations = check_group_allocation(study, scores)
    required = {(task, str(seed)) for task in catalog for seed in range(20261124, 20261129)}
    need(len(catalog) == 3 and set(allocations) == required, "Allocations differ from frozen design")
    recorded_metrics = {r["task"]: r for r in load_json(study / "manuscript_metrics.json")["tasks"]}
    full_split = unique(load_csv(study / "split_metrics.csv"), ("task", "seed"))
    classes = unique(load_csv(study / "split_class_metrics.csv"), ("task", "seed", "label"))
    pooled_classes = unique(load_csv(study / "task_class_metrics.csv"), ("task", "label"))
    saved_summary = {r["task"]: r for r in load_json(study / "summary.json")["tasks"]}
    native = load_json(run / "split_receipts.json")["units"]
    need({(r["task"], str(r["seed"])) for r in native} == required and len(native) == 15,
         "Alignment receipts differ from the 15 frozen split units")
    identical_storage = check_native_identity(run, native)
    actual_time = exact_timing(run)
    saved_time = unique(load_csv(study / "split_time_metrics.csv"), ("task", "seed", "comparator", "endpoint"))
    need(set(actual_time) == set(saved_time), "Timing table omitted a comparison")
    for key, (mid, q1, q3, includes_zero) in actual_time.items():
        saved = saved_time[key]
        need(int(saved["pairs"]) == 18 and near(saved["median_pct"], mid) and
             near(saved["q1_pct"], q1) and near(saved["q3_pct"], q3) and
             as_flag(saved["iqr_contains_zero"]) == includes_zero, f"Timing table mismatch for {key}")
    ledger = load_csv(run / "node_ledger.csv")
    need(bool(ledger), "Native ledger is empty")
    unique(ledger, ("task", "seed", "backend", "path"))
    ledger_counts = defaultdict(Counter)
    for r in ledger:
        key = (r["task"], r["seed"])
        need(key in required and r["backend"] in BACKENDS, "Unexpected ledger unit")
        member_ids = json.loads(r["member_ids"])
        need(len(member_ids) == int(r["n_samples"]) and len(set(member_ids)) == len(member_ids), "Invalid routed membership")
        need({str(i) for i in member_ids} <= allocations[key]["train"], "A routed row is outside the training partition")
        node_truth = {labels[r["task"], str(i)]["label"] for i in member_ids}
        need(as_flag(r["pure"]) == (len(node_truth) == 1), f"Exact class support mismatch for {r['path']} in {key}")
        gate = len(member_ids) >= 2
        numeric = float.fromhex(r["impurity_hex"]) > Fraction(1, 2**52)
        stop = r["backend"] == "guard" and gate and numeric and len(node_truth) == 1
        enter = gate and numeric and not stop
        expected = {"passes_nonimpurity_gates": gate, "pure_opportunity": gate and len(node_truth) == 1,
                    "old_would_search": gate and numeric, "guard_intercept": stop, "search_entered": enter,
                    "residual_pure_search": enter and len(node_truth) == 1}
        need(all(as_flag(r[k]) == v for k, v in expected.items()), f"Stopping ledger mismatch in {key}")
        need(not as_flag(r["accepted_split"]) or enter, "Accepted split without search")
        observed_flags = {flag_name for _, flag_name in FLAGS.values()}
        ledger_counts[(*key, r["backend"])].update(k for k in observed_flags if as_flag(r[k]))
    need(set(ledger_counts) == {(*s, arm) for s in required for arm in BACKENDS}, "Incomplete backend ledger")
    for task, design in catalog.items():
        rows = [r for r in scores.values() if r["task"] == task]
        vocabulary = {r["label"] for (t, _), r in labels.items() if t == task}
        measured = recorded_metrics[task]
        need(measured["N"] == sum(k[0] == task for k in labels) == design["N"] and
             measured["d"] == design["d"] and measured["K"] == len(vocabulary) == design["K"], f"Dataset dimensions differ for {task}")
        pooled = accuracy(rows)
        need(all(measured[k] == v for k, v in pooled.items() if k in measured), f"Pooled accuracy differs for {task}")
        need(all(saved_summary[task][k] == v for k, v in pooled.items()), f"Pooled summary differs for {task}")
        for label in vocabulary:
            class_pooled = accuracy([r for r in rows if r["truth"] == label])
            need(all(int(pooled_classes[task, label][k]) == v for k, v in class_pooled.items()),
                 f"Pooled class table differs for {task}/{label}")
        seeds = sorted(seed for t, seed in required if t == task)
        intervals = []
        task_events = Counter()
        for seed in seeds:
            subset = [r for r in rows if r["seed"] == seed]
            reference = full_split[task, seed]
            recounted = accuracy(subset)
            need(all(int(reference[k]) == v for k, v in recounted.items()), f"Split accuracy differs on {task}/{seed}")
            intervals.append(delta(recounted))
            for label in vocabulary:
                by_class = accuracy([r for r in subset if r["truth"] == label])
                need(all(int(classes[task, seed, label][k]) == v for k, v in by_class.items()),
                     f"Class accuracy differs on {task}/{seed}/{label}")
            for key, (arm, flag_name) in FLAGS.items():
                count = ledger_counts[task, seed, arm][flag_name]
                need(int(reference[key]) == count, f"Split event count differs on {task}/{seed}/{key}")
                task_events[key] += count
        need(near(measured["delta_min_pp"], min(intervals)) and near(measured["delta_max_pp"], max(intervals)),
             f"Split accuracy range differs for {task}")
        need(all(measured[k] == v for k, v in task_events.items()), f"Task event count differs for {task}")
        for endpoint in ENDPOINTS:
            entries = [actual_time[task, seed, "control", endpoint] for seed in seeds]
            need(near(measured[f"time_{endpoint}_pct"], mean(r[0] for r in entries)) and
                 measured[f"iqr_{endpoint}"] == sum(r[3] for r in entries), f"Task timing summary differs for {task}")
            official = [actual_time[task, seed, "official", endpoint] for seed in seeds]
            need(near(saved_summary[task][f"official_time_{endpoint}_pct"], mean(r[0] for r in official)) and
                 saved_summary[task][f"official_iqr_{endpoint}"] == sum(r[3] for r in official),
                 f"Secondary task timing summary differs for {task}")
    return {"status": "PASS", "tasks": len(catalog), "splits": len(required), "query_appearances": len(scores),
            "node_rows": len(ledger), "paired_split_timing_endpoints": len(actual_time),
            "official_control_meaningful_arrays_identical": len(native), "official_control_raw_node_storage_identical": identical_storage}


def verify(root):
    member_count = check_archive_manifest(root)
    verified_originals, lineage = verify_member_lineage(root)
    original = run_original(root, "verify.py")
    need(original["status"] == "PASS", "The original historical supplement failed verification")
    check_glass_record(original["glass_local_rounding_and_probe"])
    prospective = verify_r5(root, verified_originals)
    return {"status": "PASS", "manifest_files": member_count, "lineage": lineage, "historical": original, "prospective_r5": prospective,
            "models_trained_during_recount": 0}


if __name__ == "__main__":
    print(json.dumps(verify(Path(__file__).resolve().parent), ensure_ascii=False, indent=2))
