"""Score the prospective comparison after its complete blinded run is verified."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from itertools import permutations
import json
import math
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile

import numpy as np

from released_sources import MEMBERS, parse_member


SEEDS = tuple(range(20261124, 20261129))
BACKENDS = ("official", "control", "guard")
ENDPOINTS = {"full": "full_ns", "tree": "tree_ns"}
PREDICTIONS = "predictions.csv"
LEDGER = "node_ledger.csv"
TIMINGS = "timings_raw.csv"
CORE_FILES = (PREDICTIONS, LEDGER, TIMINGS, "split_receipts.json")
METRIC_FIELDS = (
    "task", "N", "d", "K", "M", "correct_A", "correct_B", "G", "H", "U",
    "delta_min_pp", "delta_max_pp", "opp_A", "opp_B", "pure_A", "stop_B",
    "residual_B", "accepted_A", "accepted_B", "time_full_pct", "time_tree_pct",
    "iqr_full", "iqr_tree",
)
BEIJING = timezone(timedelta(hours=8))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    hasher = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        require(set(fields) <= set(rows.fieldnames or []), f"Missing CSV columns in {path.name}")
        return list(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def write_csv(path, rows):
    require(bool(rows), f"Empty output table {path.name}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def split_key(row):
    return row["task"], int(row["seed"])


def flag(value):
    string = str(value).strip().lower()
    require(string in {"0", "1", "true", "false"}, f"Invalid boolean {value!r}")
    return string in {"1", "true"}


def sealed_input(run):
    seal_path = run / "prediction_seal.json"
    result = read_json(seal_path)
    require(result["status"] == "SEALED" and result["complete"] is True and result["scored"] is False
            and result["query_labels_opened"] is False, "Blinded run seal does not attest completion")
    files = result["files"]
    if isinstance(files, list):
        file_map = {entry["path"]: entry["sha256"] for entry in files}
        require(len(file_map) == len(files), "The seal repeats a member")
        files = file_map
    require(isinstance(files, dict), "The seal must contain a file manifest")
    require(set(CORE_FILES) <= files.keys(), "The seal omits a prediction, trace, timing or receipt file")
    for name, entry in files.items():
        path = (run / name).resolve()
        require(path.is_relative_to(run.resolve()), f"Invalid sealed path {name!r}")
        check = entry if isinstance(entry, str) else entry["sha256"]
        require(digest(path) == check, f"Sealed bytes changed for {name}")
    return digest(seal_path), result


def check_phase_hashes(study, seal, lock):
    require(seal["protocol_sha256"] == lock["sha256"] and seal["catalog_sha256"] == lock["catalog_sha256"],
            "Run scope differs from the locked protocol")
    named = {"protocol_lock_sha256": "protocol_lock.json", "group_seal_sha256": "group_seal.json",
             "input_seal_sha256": "input_seal.json", "environment_sha256": "environment.json"}
    for field, filename in named.items():
        require(digest(study / filename) == seal[field], f"Run seal cites different bytes for {filename}")
    for name, expected in seal["scripts"].items():
        require(Path(name).name == name and digest(study.parent / "tools" / name) == expected,
                f"Fitting script does not match its prediction-seal digest for {name}")
    group = read_json(study / "group_seal.json")
    inputs = read_json(study / "input_seal.json")
    require(group["target_values_decoded"] == inputs["query_label_appearances_decoded"] == 0,
            "Early stage ledger reports target access outside the protocol")
    require(group["split_count"] == inputs["split_count"] == seal["splits"] == 15,
            "A stage omits one or more of the 15 locked splits")
    require(digest(study / "metadata.json") == group["metadata_sha256"] and
            digest(study / "download_receipt.json") == group["download_receipt_sha256"] and
            digest(study / "label_source_seal.json") == inputs["label_source_seal_sha256"] and
            seal["group_seal_sha256"] == inputs["group_seal_sha256"],
            "Intake receipts differ from the prelabel phase seals")
    project = study.parent.resolve()
    for phase in (group, inputs):
        for name, expected in phase["files"].items():
            path = (project / name).resolve()
            require(path.is_relative_to(study.resolve()) and digest(path) == expected,
                    f"Prelabel sealed member changed for {name}")


def load_predictions(run, required_splits):
    rows = read_csv(run / PREDICTIONS, ("task", "seed", "query_id", "A", "control", "B"))
    grouped = defaultdict(dict)
    for row in rows:
        key = split_key(row)
        qid = int(row["query_id"])
        require(qid >= 0 and qid not in grouped[key], f"Repeated or invalid query ID on {key}")
        require(all(row[v] != "" for v in ("A", "control", "B")), f"Missing prediction for {key}")
        grouped[key][qid] = row
    require(set(grouped) == required_splits, "Prediction coverage differs from the locked 15 splits")
    return grouped


def load_ledger(run, required_splits):
    flags = ("pure", "passes_nonimpurity_gates", "pure_opportunity", "old_would_search",
             "search_entered", "guard_intercept", "residual_pure_search", "accepted_split")
    rows = read_csv(run / LEDGER, ("task", "seed", "backend", "path", "node", "n_samples",
                                 "weighted_mass_hex", "impurity_hex", "epsilon_hex", *flags))
    summary = defaultdict(Counter)
    seen_nodes = defaultdict(set)
    seen_paths = defaultdict(set)
    for row in rows:
        key = (*split_key(row), row["backend"])
        node = int(row["node"])
        path = row["path"]
        require(node >= 0 and node not in seen_nodes[key] and path not in seen_paths[key], f"Duplicate node in {key}")
        seen_nodes[key].add(node)
        seen_paths[key].add(path)
        state = {f: flag(row[f]) for f in flags}
        epsilon = float.fromhex(row["epsilon_hex"])
        impurity = float.fromhex(row["impurity_hex"])
        mass = float.fromhex(row["weighted_mass_hex"])
        require(epsilon == 2.0 ** -52 and math.isfinite(impurity) and math.isfinite(mass) and mass > 0,
                f"Invalid node arithmetic in {key} at {node}")
        require(int(row["n_samples"]) > 0, f"Empty node in {key} at {node}")
        opportunity = state["pure"] and state["passes_nonimpurity_gates"]
        baseline_search = state["passes_nonimpurity_gates"] and impurity > epsilon
        interception = row["backend"] == "guard" and opportunity and baseline_search
        entered = baseline_search and not interception
        expected = {"pure_opportunity": opportunity, "old_would_search": baseline_search,
                    "guard_intercept": interception, "search_entered": entered,
                    "residual_pure_search": state["pure"] and entered}
        require(all(state[name] == value for name, value in expected.items()),
                f"Stopping decision disagrees with recorded node state in {key} at {node}")
        require(not state["accepted_split"] or entered, f"Accepted split without a search in {key}")
        summary[key].update(state)
        summary[key]["nodes"] += 1
    require(set(summary) == {(*s, b) for s in required_splits for b in BACKENDS},
            "Node ledger does not cover all locked split/backend units")
    for key, row in summary.items():
        require(seen_nodes[key] == set(range(row["nodes"])), f"Incomplete native node IDs for {key}")
        require(row["nodes"] == 2 * row["accepted_split"] + 1, f"Invalid binary-tree size for {key}")
    return summary


def linear_quantile(values, probability):
    ordered = sorted(values)
    rank = (len(ordered) - 1) * probability
    lo = math.floor(rank)
    hi = math.ceil(rank)
    return ordered[lo] + (rank - lo) * (ordered[hi] - ordered[lo])


def load_timings(run, required_splits):
    times = read_csv(run / TIMINGS, ("task", "seed", "block", "rep", "backend", "order",
                                    "endpoint_order", *ENDPOINTS.values()))
    blocks = defaultdict(dict)
    for row in times:
        pair = (*split_key(row), int(row["block"]), int(row["rep"]))
        backend = row["backend"]
        require(backend in BACKENDS and backend not in blocks[pair], f"Duplicate/unexpected timed backend at {pair}")
        require(pair[2] in range(6) and pair[3] in range(3), f"Unexpected block or repeat index at {pair}")
        require(row["endpoint_order"] == ("full/tree" if (pair[2] + pair[3]) % 2 == 0 else "tree/full"),
                f"Endpoint order differs from the locked alternating schedule at {pair}")
        elapsed = {label: int(row[column]) for label, column in ENDPOINTS.items()}
        require(all(dt > 0 for dt in elapsed.values()), f"Nonpositive elapsed time at {pair}")
        blocks[pair][backend] = (int(row["order"]), elapsed)
    require(len(blocks) == len(required_splits) * 18, "Expected 18 complete timing pairs per split")
    require({key[:2] for key in blocks} == required_splits, "Timing coverage differs from the locked splits")
    block_orders = defaultdict(dict)
    ratios = defaultdict(list)
    for (*split, block, rep), backends in blocks.items():
        require(set(backends) == set(BACKENDS), f"Incomplete paired timing at {split}/{block}/{rep}")
        order_values = [value[0] for value in backends.values()]
        require(set(order_values) == {0, 1, 2}, "Timing order must enumerate all three zero-based positions")
        order = tuple(sorted(backends, key=lambda b: backends[b][0]))
        block_orders[(*split, block)][rep] = order
        for comparator in ("control", "official"):
            for endpoint in ENDPOINTS:
                baseline = backends[comparator][1][endpoint]
                guard = backends["guard"][1][endpoint]
                ratios[(*split, comparator, endpoint)].append(100.0 * (guard - baseline) / baseline)
    require(all(len(repetitions) == 3 and len(set(repetitions.values())) == 1
                for repetitions in block_orders.values()), "A block lacks three repetitions or changes backend order")
    result = {}
    for task, seed in sorted(required_splits):
        orders = [next(iter(reps.values())) for (t, s, _), reps in block_orders.items() if (t, s) == (task, seed)]
        require(len(orders) == 6 and set(orders) == set(permutations(BACKENDS)),
                f"Timing backends were not permutation-balanced on {task}/{seed}")
        for comparator in ("control", "official"):
            for endpoint in ENDPOINTS:
                values = ratios[task, seed, comparator, endpoint]
                require(len(values) == 18, f"Incomplete paired timing on {task}/{seed}")
                q1, q3 = (linear_quantile(values, p) for p in (0.25, 0.75))
                result[task, seed, comparator, endpoint] = {
                    "pairs": len(values), "median_pct": median(values), "q1_pct": q1, "q3_pct": q3,
                    "iqr_contains_zero": q1 <= 0 <= q3,
                }
    return result


def check_split_receipts(study, run, required_splits, predictions, ledger):
    units = read_json(run / "split_receipts.json")["units"]
    by_split = {split_key(unit): unit for unit in units}
    require(len(units) == len(by_split) == len(required_splits) and set(by_split) == required_splits,
            "Receipt list does not cover the locked 15 splits exactly once")
    recorded_to_ledger = {"nodes": "nodes", "pure_opportunities": "pure_opportunity",
                          "searches": "search_entered", "interceptions": "guard_intercept",
                          "residual_pure_searches": "residual_pure_search", "accepted_splits": "accepted_split"}
    for (task, seed), unit in by_split.items():
        require(unit["query_count"] == len(predictions[task, seed]), f"Unexpected query count on {task}/{seed}")
        input_path = study / "inputs" / task / f"{seed}.npz"
        require(digest(input_path) == unit["input_sha256"], f"Split input changed since fitting on {task}/{seed}")
        require(set(unit["backend_counts"]) == set(BACKENDS), f"Incomplete backend receipts on {task}/{seed}")
        for backend in BACKENDS:
            reference = ledger[task, seed, backend]
            recorded = unit["backend_counts"][backend]
            require(all(recorded[k] == reference[v] for k, v in recorded_to_ledger.items()),
                    f"Receipt totals disagree with node ledger on {task}/{seed}/{backend}")
        require(unit["official_control_bitwise"] is True, f"Unaligned official/control tree on {task}/{seed}")
        check_native_arrays(run / "native" / task / str(seed), predictions[task, seed], unit)
    return by_split


def check_native_arrays(directory, prediction, receipt):
    task, seed = split_key(receipt)
    with np.load(directory / "official" / "tree.npz", allow_pickle=False) as official, \
         np.load(directory / "control" / "tree.npz", allow_pickle=False) as control:
        require(set(official.files) == set(control.files), f"Native tree array fields differ on {task}/{seed}")
        for name in official.files:
            a, c = official[name], control[name]
            require(a.dtype == c.dtype and a.shape == c.shape, f"Native tree array layout differs for {name} on {task}/{seed}")
            if name != "state_nodes_raw_bytes":
                require(a.tobytes() == c.tobytes(), f"Native tree field {name} differs on {task}/{seed}")
        a, c = official["state_nodes_raw_bytes"], control["state_nodes_raw_bytes"]
        layout = read_json(directory / "official" / "intake.json")["tree_layout"]
        require(layout == read_json(directory / "control" / "intake.json")["tree_layout"],
                f"Stored native layouts differ on {task}/{seed}")
        used = {i for item in layout["fields"] for i in range(item["offset"], item["offset"] + item["size"])}
        diff = np.flatnonzero(a != c)
        require(not any(int(i) % layout["itemsize"] in used for i in diff), f"Meaningful stored node bytes differ on {task}/{seed}")
        require(bool(len(diff) == 0) == receipt["node_storage"]["identical"],
                f"Native padding comparison differs from the recorded alignment on {task}/{seed}")
    for backend, arm in (("official", "A"), ("control", "control"), ("guard", "B")):
        with np.load(directory / backend / "predictions.npz", allow_pickle=False) as native:
            indexed = {int(i): str(int(y)) for i, y in zip(native["query_id"], native["predictions"], strict=True)}
        require(indexed == {i: row[arm] for i, row in prediction.items()},
                f"Native predictions differ from the tabular record on {task}/{seed}/{backend}")


def read_allocations(study, catalog, predictions):
    group_rows, allocation_rows = [], []
    group_lookup, allocated = {}, {}
    for task, dimensions in catalog.items():
        with np.load(study / "groups" / f"{task}.npz", allow_pickle=False) as data:
            ids = [int(x) for x in data["row_id"]]
            group = [x.decode("ascii") if isinstance(x, bytes) else str(x) for x in data["group_sha256"]]
        require(ids == list(range(int(dimensions["N"]))) and len(group) == len(ids),
                f"Feature-group IDs differ from the source catalog for {task}")
        require(all(len(k) == 64 and all(c in "0123456789abcdef" for c in k) for k in group),
                f"Malformed feature-group hash on {task}")
        group_lookup[task] = dict(zip(ids, group))
        group_rows.extend({"task": task, "row_id": i, "group_sha256": key} for i, key in zip(ids, group))
        for seed in SEEDS:
            with np.load(study / "splits" / task / f"{seed}.npz", allow_pickle=False) as data:
                train = [int(i) for i in data["train_id"]]
                query = [int(i) for i in data["query_id"]]
            require(train == sorted(set(train)) and query == sorted(set(query)),
                    f"Allocation is not in stable source order on {task}/{seed}")
            require(set(train).isdisjoint(query) and set(train + query) == set(ids),
                    f"Train and query do not partition the source rows on {task}/{seed}")
            require({group[i] for i in train}.isdisjoint(group[i] for i in query),
                    f"A feature group crosses the allocation on {task}/{seed}")
            require(set(query) == predictions[task, seed].keys(), f"Prediction rows differ from allocation on {task}/{seed}")
            allocated[task, seed] = set(train), set(query)
            allocation_rows.extend({"task": task, "seed": seed, "role": role, "row_id": i}
                                   for role, rows in (("train", train), ("query", query)) for i in rows)
    return group_lookup, group_rows, allocation_rows, allocated


def read_labels(study, catalog, group_lookup):
    label_seal = read_json(study / "label_source_seal.json")
    require(label_seal["status"] == "SEALED_SOURCE_ONLY" and label_seal["target_values_decoded"] == 0,
            "Label-source seal does not record the unopened source stage")
    source_records = label_seal["tasks"]
    require(set(source_records) == set(catalog), "Label-source seal differs from the three locked tasks")
    all_labels, selected = [], {}
    for task, dimensions in catalog.items():
        receipt = source_records[task]
        require(receipt["N"] == dimensions["N"] and receipt["K"] == dimensions["K"] and
                receipt["row_width"] == dimensions["d"] + 1,
                f"Label-source receipt differs from the locked dimensionality for {task}")
        archive = study / "raw" / f"{task}.zip"
        require(digest(archive) == receipt["archive_sha256"], f"Source archive changed for {task}")
        member = receipt["member"]
        require(Path(member).name == MEMBERS[task], f"Selected archive member does not follow the locked protocol for {task}")
        with ZipFile(archive) as z:
            data = z.read(member)
        member_digest = sha256(data).hexdigest()
        require(member_digest == receipt["member_sha256"], f"Source member changed for {task}")
        rows = parse_member(data, task, int(dimensions["d"]))
        require({i: key for i, label, key in rows} == group_lookup[task],
                f"Raw feature-group hashes differ from the blinded intake evidence on {task}")
        all_labels.extend({"task": task, "row_id": i, "label": label} for i, label, key in rows)
        selected[task] = (MEMBERS[task], data)
    return all_labels, selected


def check_membership_and_purity(run, truth_rows, allocated):
    labels = {(r["task"], r["row_id"]): r["label"] for r in truth_rows}
    rows = read_csv(run / LEDGER, ("task", "seed", "backend", "node", "member_ids", "pure", "n_samples"))
    for row in rows:
        key = split_key(row)
        ids = json.loads(row["member_ids"])
        members = set(ids)
        train, _ = allocated[key]
        require(len(members) == len(ids) == int(row["n_samples"]) and members <= train,
                f"Invalid routed membership on {key}/{row['backend']}/{row['node']}")
        if int(row["node"]) == 0:
            require(members == train, f"Root membership differs from training allocation on {key}/{row['backend']}")
        support = {labels[row["task"], i] for i in members}
        require(flag(row["pure"]) == (len(support) == 1),
                f"Native pure flag disagrees with exact positive-weight label support on {key}/{row['backend']}/{row['node']}")


def classification_metrics(records):
    out = Counter({key: 0 for key in ("M", "correct_A", "correct_C", "correct_B", "G", "H", "U", "changed")})
    for row in records:
        a, c, b, y = (row[k] for k in ("A", "control", "B", "truth"))
        out.update({"M": 1, "correct_A": a == y, "correct_C": c == y, "correct_B": b == y,
                    "G": a != y == b, "H": b != y == a, "U": a != y and b != y and a != b,
                    "changed": a != b})
    require(out["G"] - out["H"] == out["correct_B"] - out["correct_A"], "Paired correctness identity failed")
    require(out["G"] + out["H"] + out["U"] == out["changed"], "Prediction transition partition failed")
    size = out["M"]
    return {**out, "acc_A_pct": 100 * out["correct_A"] / size if size else None,
            "acc_B_pct": 100 * out["correct_B"] / size if size else None,
            "delta_pp": 100 * (out["G"] - out["H"]) / size if size else None}


def combine(truth_rows, catalog, predictions, ledger, timings, receipts):
    truth = defaultdict(dict)
    for row in truth_rows:
        task, idx, y = row["task"], int(row["row_id"]), row["label"]
        require(task in catalog and idx >= 0 and y != "" and idx not in truth[task], f"Invalid source label row {task}/{idx}")
        truth[task][idx] = y
    tasks, splits, classes, scored, timing_rows = [], [], [], [], []
    for task, properties in catalog.items():
        expected_rows, predictors = int(properties["N"]), int(properties["d"])
        label_map = truth[task]
        require(label_map.keys() == set(range(expected_rows)), f"Source IDs do not match N on {task}")
        vocab = sorted(set(label_map.values()))
        require(len(vocab) == int(properties["K"]), f"Observed label vocabulary differs from locked source catalog on {task}")
        all_records, task_splits = [], []
        for seed in SEEDS:
            query_records = []
            for idx, output in sorted(predictions[task, seed].items()):
                require(idx in label_map and all(output[k] in vocab for k in ("A", "control", "B")),
                        f"Unknown query ID or predicted class on {task}/{seed}/{idx}")
                query_records.append({"task": task, "seed": seed, "query_id": idx,
                                      "A": output["A"], "control": output["control"],
                                      "B": output["B"], "truth": label_map[idx]})
            all_records.extend(query_records)
            for y in vocab:
                classes.append({"task": task, "seed": seed, "label": y,
                                **classification_metrics(row for row in query_records if row["truth"] == y)})
            a, c, b = (ledger[task, seed, backend] for backend in BACKENDS)
            metrics = {"task": task, "seed": seed, **classification_metrics(query_records),
                       "A_control_bitwise": receipts[task, seed]["official_control_bitwise"],
                       "A_control_prediction_agreement": all(r["A"] == r["control"] for r in query_records),
                       "opp_A": a["pure_opportunity"], "opp_C": c["pure_opportunity"], "opp_B": b["pure_opportunity"],
                       "pure_A": a["residual_pure_search"], "pure_C": c["residual_pure_search"],
                       "stop_B": b["guard_intercept"], "residual_B": b["residual_pure_search"],
                       "accepted_A": a["accepted_split"], "accepted_C": c["accepted_split"], "accepted_B": b["accepted_split"],
                       "nodes_A": a["nodes"], "nodes_C": c["nodes"], "nodes_B": b["nodes"]}
            for comparator in ("control", "official"):
                for endpoint in ENDPOINTS:
                    entry = timings[task, seed, comparator, endpoint]
                    timing_rows.append({"task": task, "seed": seed, "comparator": comparator, "endpoint": endpoint, **entry})
                    for k, v in entry.items():
                        metrics[f"{comparator}_{endpoint}_{k}"] = v
            task_splits.append(metrics)
        total = {"task": task, "N": expected_rows, "d": predictors, "K": len(vocab), **classification_metrics(all_records)}
        deltas = [row["delta_pp"] for row in task_splits]
        total.update({"delta_min_pp": min(deltas), "delta_max_pp": max(deltas), "split_count": len(task_splits)})
        for column in ("opp_A", "opp_C", "opp_B", "pure_A", "pure_C", "stop_B", "residual_B",
                       "accepted_A", "accepted_C", "accepted_B", "nodes_A", "nodes_C", "nodes_B"):
            total[column] = sum(row[column] for row in task_splits)
        for endpoint in ENDPOINTS:
            total[f"time_{endpoint}_pct"] = mean(row[f"control_{endpoint}_median_pct"] for row in task_splits)
            total[f"iqr_{endpoint}"] = sum(row[f"control_{endpoint}_iqr_contains_zero"] for row in task_splits)
            total[f"official_time_{endpoint}_pct"] = mean(row[f"official_{endpoint}_median_pct"] for row in task_splits)
            total[f"official_iqr_{endpoint}"] = sum(row[f"official_{endpoint}_iqr_contains_zero"] for row in task_splits)
        tasks.append(total)
        splits.extend(task_splits)
        scored.extend(all_records)
    return tasks, splits, classes, scored, timing_rows


def score(study, released_digest):
    run = study / "run"
    lock = read_json(study / "protocol_lock.json")
    catalog_file = study / "design_catalog.json"
    require(digest(catalog_file) == lock["catalog_sha256"], "Locked dataset catalog changed")
    require(digest(study.parent / lock["file"]) == lock["sha256"], "Locked protocol changed")
    catalog = {row["task"]: row for row in read_json(catalog_file)}
    require(len(catalog) == 3, "The frozen protocol specifies three tasks")
    runs = {(task, seed) for task in catalog for seed in SEEDS}
    seal_digest, seal = sealed_input(run)
    require(seal_digest == released_digest, "The present prediction seal has not been released for scoring")
    release_file = study / "score_release.json"
    release = read_json(release_file)
    require(release["status"] == "PASS" and release["unblinded"] is False and
            release["prediction_seal_sha256"] == seal_digest and release["aligned_splits"] == 15 and
            release["artifacts_rehashed"] == len(seal["files"]) and
            release["full_timings"] == release["tree_timings"] == 810,
            "The independent release is missing or pertains to a different run")
    check_phase_hashes(study, seal, lock)
    predictions = load_predictions(run, runs)
    ledger = load_ledger(run, runs)
    timings = load_timings(run, runs)
    receipts = check_split_receipts(study, run, runs, predictions, ledger)
    group_lookup, group_rows, allocation_rows, allocated = read_allocations(study, catalog, predictions)
    require(seal["query_appearances"] == sum(len(rows) for rows in predictions.values()) and
            seal["node_rows"] == sum(row["nodes"] for row in ledger.values()) and
            seal["timing_pairs"] == 810 and seal["backends"] == list(BACKENDS),
            "A sealed run total disagrees with the unscored evidence")
    first_read = datetime.now(BEIJING)
    require(datetime.fromisoformat(seal["created_at_utc"]) <=
            datetime.fromisoformat(release["authorized_at_utc8"]) <= first_read,
            "The timestamp order of the blind seal, authorization and label read is invalid")
    before_truth = first_read.isoformat(timespec="milliseconds")
    truth_rows, sources = read_labels(study, catalog, group_lookup)
    check_membership_and_purity(run, truth_rows, allocated)
    tasks, splits, classes, scored, timing_rows = combine(truth_rows, catalog, predictions, ledger, timings, receipts)
    require(sealed_input(run)[0] == seal_digest, "Sealed run changed during scoring")
    truth_file = study / "labels_for_recount.csv"
    write_csv(truth_file, truth_rows)
    write_csv(study / "groups_for_recount.csv", group_rows)
    write_csv(study / "allocations_for_recount.csv", allocation_rows)
    for task, (name, data) in sources.items():
        destination = study / "selected_source_members" / task / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    summary = {"status": "PASS", "prediction_seal_sha256": seal_digest, "first_scoring_read_utc8": before_truth,
               "score_release_sha256": digest(release_file), "scoring_authorized_utc8": release["authorized_at_utc8"],
               "truth_sha256": digest(truth_file), "label_source_seal_sha256": digest(study / "label_source_seal.json"),
               "tasks": tasks, "splits": splits,
               "official_control_bitwise": sum(unit["official_control_bitwise"] is True for unit in receipts.values()),
               "pairing": "18 matching block/repeat timings per endpoint per split",
               "primary_timing": "guard vs same-toolchain unmodified control", "secondary_timing": "guard vs official wheel"}
    write_csv(study / "paired_predictions_scored.csv", scored)
    write_csv(study / "split_metrics.csv", splits)
    write_csv(study / "split_class_metrics.csv", classes)
    tasks_and_labels = sorted({(r["task"], r["label"]) for r in truth_rows})
    write_csv(study / "task_class_metrics.csv", [
        {"task": task, "label": label,
         **classification_metrics(r for r in scored if r["task"] == task and r["truth"] == label)}
        for task, label in tasks_and_labels
    ])
    write_csv(study / "split_time_metrics.csv", timing_rows)
    write_json(study / "manuscript_metrics.json", {"tasks": [{key: task[key] for key in METRIC_FIELDS} for task in tasks]})
    write_json(study / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--released-prediction-seal-sha256", required=True)
    args = parser.parse_args()
    result = score(args.study.resolve(), args.released_prediction_seal_sha256)
    print(json.dumps({"status": result["status"], "tasks": result["tasks"]}, ensure_ascii=False))
