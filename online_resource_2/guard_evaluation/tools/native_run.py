
"""Seal the prospective native trajectories before any query-label access."""

import argparse
import csv
import itertools
import json
import os
import queue
import subprocess
import sys
import threading
import traceback
from pathlib import Path

from native_preflight import BACKENDS, HISTORY, ROOT, STUDY, THREAD_ENV, read_json, sha, utc, write_json
from native_worker import TIMING_FIELDS, byte_identical, node_storage_compare, write_csv

WORKER = Path(__file__).with_name("native_worker.py")
PREFLIGHT = Path(__file__).with_name("native_preflight.py")
SEEDS = tuple(range(20261124, 20261129))
TASKS = ("Robot", "WiFi", "Accent")
PREDICTIONS = ("task", "seed", "query_id", "A", "control", "B")
LEDGER = (
    "task", "seed", "backend", "path", "node", "n_samples", "weighted_mass_hex", "impurity_hex",
    "epsilon_hex", "pure", "passes_nonimpurity_gates", "pure_opportunity", "old_would_search",
    "search_entered", "guard_intercept", "residual_pure_search", "accepted_split", "feature",
    "threshold_hex", "member_ids", "member_sha256", "predicted_training_class",
)
COMBINED_TIMING = ("task", "seed", "backend", *TIMING_FIELDS)


class Worker:
    def __init__(self, task, seed, kind, input_path, digest, destination, cpu):
        destination.mkdir()
        self.destination = destination
        self.kind = kind
        self.command = [
            sys.executable, "-B", "-X", "utf8", str(WORKER), task, str(seed), kind, str(input_path),
            digest, str(destination), str(cpu),
        ]
        self.stderr = (destination / "stderr.log").open("xb")
        try:
            self.process = subprocess.Popen(
                self.command, cwd=ROOT, env={**os.environ, **THREAD_ENV},
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        except BaseException:
            self.stderr.close()
            raise
        self.messages = queue.Queue()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        try:
            with (self.destination / "stdout.log").open("xb") as log:
                for line in iter(self.process.stdout.readline, b""):
                    log.write(line)
                    log.flush()
                    self.messages.put(line.strip())
        finally:
            self.messages.put(None)

    def require(self, expected):
        try:
            observed = self.messages.get(timeout=60)
        except queue.Empty as exc:
            raise RuntimeError(f"{self.kind} timed out waiting for {expected!r}; see {self.destination}") from exc
        if observed != expected:
            raise RuntimeError(f"{self.kind} expected {expected!r}, read {observed!r}; see {self.destination}")

    def send(self, command):
        self.process.stdin.write((command + "\n").encode("ascii"))
        self.process.stdin.flush()

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=30)
        if not self.process.stdin.closed:
            self.process.stdin.close()
        self.reader.join(timeout=5)
        self.process.stdout.close()
        self.stderr.close()


def read_csv(path):
    with path.open(encoding="utf8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_npz(np, path):
    with np.load(path, allow_pickle=False) as stored:
        return {name: stored[name] for name in stored.files}


def materialize_ledger(np, task, seed, kind, native, blind):
    sys.path.insert(0, str(HISTORY))
    from node_diagnosis import native_records

    assert np.isfinite(native["B1_impurity"]).all()
    rows = native_records(
        native, "B1", blind["x"], blind["train_id"], blind["y_train"], blind["weights"], kind == "guard",
    )
    ledger = []
    for trace in rows.values():
        record = {
            "task": task, "seed": seed, "backend": kind, "path": trace["path"], "node": trace["node"],
            "n_samples": trace["N"], "weighted_mass_hex": trace["weight_hex"],
            "impurity_hex": trace["raw_gini_hex"], "epsilon_hex": trace["epsilon_hex"], "pure": trace["pure"],
            "passes_nonimpurity_gates": trace["other_gate"],
            "pure_opportunity": int(trace["pure"] and trace["other_gate"]),
            "old_would_search": trace["old_would_search"], "search_entered": trace["searched"],
            "guard_intercept": trace["guard_intercept"], "residual_pure_search": trace["anomalous_search"],
            "accepted_split": trace["actual_split"], "feature": trace["feature"],
            "threshold_hex": trace["threshold_hex"], "member_ids": json.dumps(trace["members"], separators=(",", ":")),
            "member_sha256": trace["members_sha"], "predicted_training_class": trace["class"],
        }
        assert not record["guard_intercept"] or (record["pure"] and record["old_would_search"])
        assert record["residual_pure_search"] == (record["pure"] and record["search_entered"])
        ledger.append(record)
    assert len(ledger) == int(native["state_node_count"])
    return ledger


def summarize_unit(task, seed, input_digest, destination, environment, expected_shape=None):
    import numpy as np

    trees = {kind: read_npz(np, destination / kind / "tree.npz") for kind in BACKENDS}
    predictions = {kind: read_npz(np, destination / kind / "predictions.npz") for kind in BACKENDS}
    intake = {kind: read_json(destination / kind / "intake.json") for kind in BACKENDS}
    completed = {kind: read_json(destination / kind / "completion.json") for kind in BACKENDS}
    blind = read_npz(np, destination / "official" / "tree_input.npz")
    arrays, recompiled = trees["official"], trees["control"]
    assert set(arrays) == set(recompiled)
    diffs = [name for name in arrays if name != "state_nodes_raw_bytes" and not byte_identical(arrays[name], recompiled[name])]
    official_layout, control_layout = (intake[k]["tree_layout"] for k in ("official", "control"))
    assert official_layout == control_layout
    storage = node_storage_compare(np, arrays["state_nodes_raw_bytes"], recompiled["state_nodes_raw_bytes"], official_layout)
    official_predictions, control_predictions, guard_predictions = [predictions[k] for k in BACKENDS]
    prediction_match = byte_identical(official_predictions["predictions"], control_predictions["predictions"])
    for kind in BACKENDS:
        assert byte_identical(official_predictions["query_id"], predictions[kind]["query_id"])
        assert byte_identical(blind["weights"], predictions[kind]["weights"])
        assert intake[kind]["activation"]["sha256"] == environment["backends"][kind]["activation"]["sha256"]
        assert intake[kind]["cpu_affinity"] == completed[kind]["cpu_affinity"] == [environment["locked_cpu"]]
        pools = [*intake[kind]["threads_before_warmup"], *intake[kind]["threads_after_warmup"], *completed[kind]["threads_after_timing"]]
        assert pools and all(p["num_threads"] == 1 for p in pools)
        assert completed[kind]["status"] == "PASS"
    assert byte_identical(blind["query_id"], official_predictions["query_id"])
    aligned = not diffs and prediction_match and storage["aligned"]
    write_json(destination / "alignment.json", {
        "task": task, "seed": seed, "official_control_bitwise": aligned, "different_field_arrays": diffs,
        "query_predictions_identical": prediction_match, "node_storage": storage,
        "compared_field_arrays": [name for name in arrays if name != "state_nodes_raw_bytes"],
    })
    if not aligned:
        raise RuntimeError(f"Official/control alignment failed for {task}/{seed}, fields={diffs}, storage={storage}")
    if expected_shape is not None:
        assert len(blind["query_id"]) + len(blind["train_id"]) == expected_shape["N"]
        assert blind["x"].shape[1] == expected_shape["d"]
        assert np.array_equal(blind["query_id"], np.sort(blind["query_id"]))
        assert np.array_equal(blind["train_id"], np.sort(blind["train_id"]))

    pairs = [
        dict(task=task, seed=seed, query_id=int(id_), A=int(a), control=int(c), B=int(b))
        for id_, a, c, b in zip(blind["query_id"], official_predictions["predictions"],
                                control_predictions["predictions"], guard_predictions["predictions"], strict=True)
    ]
    write_csv(destination / "predictions.csv", pairs, PREDICTIONS)
    counts = {}
    timing_rows, ledger_rows = [], []
    for kind in BACKENDS:
        ledger = materialize_ledger(np, task, seed, kind, trees[kind], blind)
        ledger_rows.extend(ledger)
        counts[kind] = {
            "nodes": len(ledger),
            "pure_opportunities": sum(row["pure_opportunity"] for row in ledger),
            "searches": sum(row["search_entered"] for row in ledger),
            "interceptions": sum(row["guard_intercept"] for row in ledger),
            "residual_pure_searches": sum(row["residual_pure_search"] for row in ledger),
            "accepted_splits": sum(row["accepted_split"] for row in ledger),
            "mixed_interceptions": sum(row["guard_intercept"] and not row["pure"] for row in ledger),
        }
        timings = read_csv(destination / kind / "timing.csv")
        assert len(timings) == 18
        assert [int(r["block"]) for r in timings] == [b for b in range(6) for _ in range(3)]
        assert [int(r["rep"]) for r in timings] == list(range(3)) * 6
        for item in timings:
            block, rep = int(item["block"]), int(item["rep"])
            order = list(itertools.permutations(BACKENDS))[block].index(kind)
            assert int(item["order"]) == order
            assert item["endpoint_order"] == ("full/tree" if (block+rep)%2 == 0 else "tree/full")
            assert int(item["full_ns"]) > 0 and int(item["tree_ns"]) > 0
            timing_rows.append({"task": task, "seed": seed, "backend": kind, **item})
    assert counts["official"] == counts["control"]
    assert not counts["official"]["interceptions"] and not counts["control"]["interceptions"]
    write_csv(destination / "node_ledger.csv", ledger_rows, LEDGER)
    write_csv(destination / "timings_raw.csv", timing_rows, COMBINED_TIMING)
    receipt = {
        "task": task, "seed": seed, "input_sha256": input_digest, "official_control_bitwise": aligned,
        "query_count": len(pairs), "train_count": len(blind["train_id"]), "backend_counts": counts,
        "node_storage": storage, "timing_pairs": len(timing_rows), "query_labels_opened": False,
    }
    write_json(destination / "receipt.json", receipt)
    return receipt


def run_unit(task, seed, input_path, digest, destination, environment, expected_shape=None):
    workers = {}
    destination.mkdir(parents=True, exist_ok=False)
    try:
        for kind in BACKENDS:
            worker = Worker(task, seed, kind, input_path, digest, destination / kind, environment["locked_cpu"])
            workers[kind] = worker
            worker.require(b"READY")
        for block, order in enumerate(itertools.permutations(BACKENDS)):
            for position, kind in enumerate(order):
                worker = workers[kind]
                worker.send(f"{block} {position}")
                worker.require(b"BLOCK_DONE")
        for kind, worker in workers.items():
            worker.send("FINISH")
            worker.process.stdin.close()
            worker.require(b"DONE")
            assert worker.process.wait(timeout=40) == 0
        receipt = summarize_unit(task, seed, digest, destination, environment, expected_shape)
    except BaseException:
        write_json(destination / "technical_failure.json", {
            "time_utc": utc(), "exception": traceback.format_exc(), "task": task, "seed": seed,
            "process_status_before_cleanup": {k: w.process.poll() for k, w in workers.items()},
        })
        raise
    finally:
        for kind, worker in workers.items():
            worker.close()
            write_json(destination / kind / "process.json", {"command": worker.command, "exit_code": worker.process.returncode})
    return receipt


def bind_inputs(input_lock, group_lock):
    import numpy as np

    expected = {(task, seed): STUDY / "inputs" / task / f"{seed}.npz" for task in TASKS for seed in SEEDS}
    manifest = input_lock["files"]
    assert set(manifest) == {p.relative_to(ROOT).as_posix() for p in expected.values()}
    index = {(item["task"], item["seed"]): item for item in input_lock["splits"]}
    assert len(index) == len(input_lock["splits"]) == 15 and index.keys() == expected.keys()
    for (task, seed), path in expected.items():
        rel = path.relative_to(ROOT).as_posix()
        item = index[task, seed]
        assert item["path"] == rel and path.resolve() == path
        assert sha(path) == manifest[rel] == item["sha256"]
        location = group_lock["tasks"][task]["splits"][str(seed)]["path"]
        split = (ROOT / location).resolve()
        assert split == STUDY / "splits" / task / f"{seed}.npz"
        assert location in group_lock["files"]
        with np.load(path, allow_pickle=False) as fit, np.load(split, allow_pickle=False) as allocation:
            assert len(fit["train_id"]) == item["train_rows"] and len(fit["query_id"]) == item["query_rows"]
            assert np.array_equal(fit["train_id"], allocation["train_id"])
            assert np.array_equal(fit["query_id"], allocation["query_id"])
        yield task, seed, path, item["sha256"]


def authorize(protocol_digest, input_digest):
    protocol = ROOT / "prospective_guard_protocol.md"
    stages = {key: STUDY / name for key, name in (
        ("protocol_lock", "protocol_lock.json"), ("group_seal", "group_seal.json"),
        ("input_seal", "input_seal.json"), ("environment", "environment.json"),
    )}
    assert sha(protocol) == protocol_digest
    assert sha(stages["input_seal"]) == input_digest
    protocol_lock = read_json(stages["protocol_lock"])
    assert protocol_lock["sha256"] == protocol_digest
    group_lock = read_json(stages["group_seal"])
    assert group_lock["status"] == "PASS" and group_lock["split_count"] == 15
    assert group_lock["target_values_decoded"] == 0 and group_lock["protocol_sha256"] == protocol_digest
    for relative, digest in group_lock["files"].items():
        member = (ROOT / relative).resolve()
        assert member.is_relative_to(STUDY) and member.relative_to(STUDY).parts[0] in {"groups", "features", "splits"}
        assert sha(member) == digest, relative
    in_lock = read_json(stages["input_seal"])
    assert in_lock["status"] == "PASS" and in_lock["split_count"] == 15
    assert in_lock["protocol_sha256"] == protocol_digest
    assert in_lock["group_seal_sha256"] == sha(stages["group_seal"])
    assert in_lock["query_label_appearances_decoded"] == 0
    environment = read_json(stages["environment"])
    assert environment["status"] == "PASS"
    catalog_file = STUDY / "design_catalog.json"
    assert sha(catalog_file) == protocol_lock["catalog_sha256"]
    catalog = {item["task"]: item for item in read_json(catalog_file)}
    assert tuple(catalog) == TASKS
    units = list(bind_inputs(in_lock, group_lock))
    assert len(units) == 15
    lock = {"protocol_sha256": protocol_digest, **{key + "_sha256": sha(p) for key, p in stages.items()},
            "catalog_sha256": sha(catalog_file),
            "scripts": {p.name: sha(p) for p in (Path(__file__), WORKER, PREFLIGHT)},
            "input_paths": {p.relative_to(STUDY).as_posix(): digest for _, _, p, digest in units}}
    return units, environment, catalog, lock


def run_study(protocol_digest, input_digest):
    out = STUDY / "run"
    units, environment, catalog, lock = authorize(protocol_digest, input_digest)
    out.mkdir(exist_ok=False)
    write_json(out / "execution_lock.json", {"started_at_utc": utc(), **lock})
    receipts, rows_p, rows_n, rows_t = [], [], [], []
    try:
        for task, seed, path, digest in units:
            destination = out / "native" / task / str(seed)
            receipt = run_unit(task, seed, path, digest, destination, environment, catalog[task])
            receipts.append(receipt)
            rows_p.extend(read_csv(destination / "predictions.csv"))
            rows_n.extend(read_csv(destination / "node_ledger.csv"))
            rows_t.extend(read_csv(destination / "timings_raw.csv"))
            print(f"{task}/{seed} sealed split evidence: {receipt['query_count']} queries, {len(receipts)}/15", flush=True)
        assert len(receipts) == 15 and len(rows_t) == 810
        assert len({(r["task"], r["seed"], r["query_id"]) for r in rows_p}) == len(rows_p)
        write_csv(out / "predictions.csv", rows_p, PREDICTIONS)
        write_csv(out / "node_ledger.csv", rows_n, LEDGER)
        write_csv(out / "timings_raw.csv", rows_t, COMBINED_TIMING)
        write_json(out / "split_receipts.json", {"units": receipts, "query_labels_opened": False})
        _, _, _, after = authorize(protocol_digest, input_digest)
        assert lock == after
        files = {p.relative_to(out).as_posix(): sha(p) for p in sorted(out.rglob("*")) if p.is_file()}
        seal = {
            "status": "SEALED", "created_at_utc": utc(), "complete": True, "scored": False,
            "query_labels_opened": False, "splits": len(receipts), "backends": list(BACKENDS),
            "query_appearances": len(rows_p), "timing_pairs": len(rows_t), "node_rows": len(rows_n),
            **lock, "files": files,
        }
        assert all(sha(out / filename) == digest for filename, digest in files.items())
        pending = out / ".prediction_seal.pending"
        write_json(pending, seal)
        assert read_json(pending) == seal
        final_seal = out / "prediction_seal.json"
        pending.rename(final_seal)
        print(json.dumps({"status": seal["status"], "path": str(final_seal),
                          "sha256": sha(final_seal), "files": len(files)}, ensure_ascii=False), flush=True)
    except BaseException:
        write_json(out / "study_failure.json", {"time_utc": utc(), "exception": traceback.format_exc(),
                                             "completed_splits": len(receipts), "complete": False, "scored": False})
        raise


def engineering_diagnostic():
    import numpy as np

    environment = read_json(STUDY / "environment.json")
    assert environment["status"] == "PASS"
    out = STUDY / "engineering_diagnostic"
    out.mkdir(exist_ok=False)
    path = out / "synthetic.npz"
    np.savez_compressed(
        path, x_train_raw=np.array([[0., 3.], [1., 0.], [2., 3.], [3., 0.], [4., 3.], [5., 0.]]),
        x_query_raw=np.array([[.2, 3.], [1.1, 0.], [2.9, 0.], [5.2, 0.]]),
        y_train=np.array([0, 0, 1, 1, 0, 1], dtype=np.int64),
        train_id=np.arange(6, dtype=np.int64), query_id=np.arange(6, 10, dtype=np.int64),
    )
    r = run_unit("SyntheticEngineeringOnly", 20261124, path, sha(path), out / "results", environment)
    write_json(out / "result.json", {"status": "PASS", "scope": "synthetic engineering diagnostic only", **r})
    print("Synthetic engineering diagnostic PASS; no prospective split run.", flush=True)


if __name__ == "__main__":
    options = argparse.ArgumentParser()
    subs = options.add_subparsers(dest="action", required=True)
    subs.add_parser("diagnose")
    active = subs.add_parser("run")
    active.add_argument("--protocol-sha256", required=True)
    active.add_argument("--input-seal-sha256", required=True)
    args = options.parse_args()
    if args.action == "diagnose":
        engineering_diagnostic()
    else:
        run_study(args.protocol_sha256, args.input_seal_sha256)

