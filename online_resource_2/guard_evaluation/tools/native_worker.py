
"""One isolated R5 split/backend worker with blind inputs and matched timing."""

import argparse
import csv
import json
import logging
import os
import sys
from pathlib import Path
from time import perf_counter_ns

from native_preflight import BACKENDS, HISTORY, ROOT, STUDY, initialize_worker, sha, threads_checked, utc, write_json

TREE_SEED = 20261123
B1 = {
    "k_neighbors": 1,
    "distance_metric": "euclidean",
    "initial_weight": 1.0,
    "max_depth": None,
    "min_samples_split": 2,
    "random_state": TREE_SEED,
}
CART = {"max_depth": None, "min_samples_split": 2, "random_state": TREE_SEED}
INPUT_FIELDS = ("x_train_raw", "x_query_raw", "y_train", "train_id", "query_id")
TIMING_FIELDS = ("block", "rep", "order", "endpoint_order", "full_ns", "tree_ns")


def protect_worker_io(input_file, output):
    """Only this split and its own output directory are available to a worker."""
    def audit(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        location = Path(os.path.abspath(os.fsdecode(args[0]))).resolve()
        flags = args[2]
        writing = isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
        if writing and location.is_relative_to(ROOT.parent) and not location.is_relative_to(output):
            raise PermissionError(f"Worker write outside its output directory: {location}")
        if location.is_relative_to(STUDY) and location != input_file and not location.is_relative_to(output):
            raise PermissionError(f"Worker read outside its single sealed input: {location}")

    sys.addaudithook(audit)


def write_csv(path, rows, columns):
    with path.open("x", newline="", encoding="utf8") as handle:
        out = csv.DictWriter(handle, fieldnames=columns)
        out.writeheader()
        out.writerows(rows)


def byte_identical(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes(order="C") == b.tobytes(order="C")


def node_storage_compare(np, a, b, layout):
    """Compare all node storage bytes and classify any unequal padding separately."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return {"aligned": False, "identical": False, "padding_only": False}
    different = np.flatnonzero(a != b)
    if len(different) == 0:
        return {"aligned": True, "identical": True, "padding_only": False, "different_bytes": 0}
    itemsize = int(layout["itemsize"])
    field_bytes = set()
    for item in layout["fields"]:
        first = item["offset"]
        field_bytes.update(range(first, first + item["size"]))
    offsets = sorted({int(index) % itemsize for index in different})
    padding_only = not any(offset in field_bytes for offset in offsets)
    return {"aligned": padding_only, "identical": False, "padding_only": padding_only,
            "different_bytes": len(different), "offsets_within_node": offsets}


def read_blind_input(np, path, declared_digest):
    assert sha(path) == declared_digest
    with np.load(path, allow_pickle=False) as source:
        assert sorted(source.files) == sorted(INPUT_FIELDS), source.files
        x = np.asarray(source["x_train_raw"], dtype=np.float64)
        q = np.asarray(source["x_query_raw"], dtype=np.float64)
        y, ids, qids = [source[field] for field in INPUT_FIELDS[2:]]
    assert x.ndim == q.ndim == 2 and x.shape[1] == q.shape[1] and x.shape[1] > 0
    assert min(x.shape[0], q.shape[0]) > 0
    assert np.isfinite(x).all() and np.isfinite(q).all()
    for values, size in ((y, len(x)), (ids, len(x)), (qids, len(q))):
        assert values.shape == (size,) and np.issubdtype(values.dtype, np.integer)
    for values in (ids, qids):
        assert (values >= 0).all() and len(np.unique(values)) == len(values)
    assert not np.intersect1d(ids, qids).size
    return x, q, y.astype(np.int64), ids.astype(np.int64), qids.astype(np.int64)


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


def worker(task, seed, kind, input_path, input_sha256, out, cpu):
    protect_worker_io(input_path, out)
    np, proc, semicart, StandardScaler, DecisionTreeClassifier, activation, allowed = initialize_worker(kind, cpu)
    from threadpoolctl import threadpool_limits

    sys.path.insert(0, str(HISTORY))
    from guard_io import FIELDS

    logging.disable(logging.CRITICAL)
    xr, qr, y, ids, qids = read_blind_input(np, input_path, input_sha256)
    scaler = StandardScaler().fit(xr)
    x, q = scaler.transform(xr), scaler.transform(qr)
    assert np.isfinite(x).all() and np.isfinite(q).all()
    params = dict(B1, weight_increment=1.0 / len(q))

    def fit_full():
        model = semicart.SemiCART(**params)
        model.fit(x, y, X_test=q)
        return model

    def working_set():
        info = proc.memory_info()
        return {"peak_wset": int(info.peak_wset), "wset": int(info.wset), "private": int(info.private)}

    timings = []
    with threadpool_limits(limits=1):
        startup_pools = threads_checked()
        prefit = working_set()
        warm_full = fit_full()
        postfit = working_set()
        weights = np.asarray(warm_full.instance_weights_)
        preds = np.asarray(warm_full.predict(q))
        tree_arrays, layout = tree_snapshot(np, warm_full.tree_, FIELDS)
        assert np.isfinite(weights).all() and (weights > 0).all()
        assert len(weights) == len(x) and tree_arrays["B1_n_node_samples"][0] == len(x)
        assert preds.shape == (len(q),) and np.issubdtype(preds.dtype, np.integer)
        keep = np.flatnonzero(weights > 0)
        xf, yf, wf = x[keep], y[keep], weights[keep]

        def fit_tree():
            return DecisionTreeClassifier(**CART).fit(xf, yf, sample_weight=wf)

        warm_tree = fit_tree()
        tree_only_arrays, isolated_layout = tree_snapshot(np, warm_tree, FIELDS)
        assert layout == isolated_layout
        raw_diff = node_storage_compare(np, tree_arrays["state_nodes_raw_bytes"],
                                        tree_only_arrays["state_nodes_raw_bytes"], layout)
        names = [field for field, a in tree_arrays.items()
                 if field != "state_nodes_raw_bytes" and not byte_identical(a, tree_only_arrays[field])]
        if names or not raw_diff["aligned"]:
            raise AssertionError(f"Warm full estimator and isolated tree differ on {names}, node storage {raw_diff}")
        assert byte_identical(preds, warm_tree.predict(q))
        warm_pools = threads_checked()

        np.savez_compressed(out / "tree.npz", **tree_arrays)
        np.savez_compressed(out / "predictions.npz", query_id=qids, predictions=preds, weights=weights)
        if kind == "official":
            np.savez_compressed(
                out / "tree_input.npz", train_id=ids, query_id=qids, y_train=y, x=x, q=q,
                mean=scaler.mean_, scale=scaler.scale_, weights=weights,
            )
        write_json(out / "intake.json", {
            "task": task, "seed": seed, "backend": kind, "pid": proc.pid,
            "input_sha256": input_sha256, "activation": activation, "cpu_affinity": proc.cpu_affinity(),
            "allowed_cpus_before_pin": allowed, "threads_before_warmup": startup_pools,
            "threads_after_warmup": warm_pools, "train_count": len(x), "query_count": len(q),
            "predictor_count": x.shape[1], "peak_before": prefit, "peak_after_first_fit": postfit,
            "retained_model_bytes": tree_arrays["state_nodes_raw_bytes"].nbytes + tree_arrays["state_values"].nbytes,
            "model": params, "cart": CART, "tree_layout": layout,
            "untimed_warmup": {"full_fit": 1, "isolated_fit": 1, "tree_alignment": True, "node_storage": raw_diff},
            "query_labels_opened": False, "clock": "time.perf_counter_ns",
        })

        completed_blocks = 0
        print("READY", flush=True)
        try:
            for incoming in sys.stdin:
                command = incoming.strip()
                if command == "FINISH":
                    break
                block, order = map(int, command.split())
                assert block == completed_blocks and 0 <= order < 3
                for rep in range(3):
                    endpoints = ("full", "tree") if (block + rep) % 2 == 0 else ("tree", "full")
                    record = {"block": block, "rep": rep, "order": order, "endpoint_order": "/".join(endpoints)}
                    for endpoint in endpoints:
                        t = perf_counter_ns()
                        fitted = fit_full() if endpoint == "full" else fit_tree()
                        record[endpoint + "_ns"] = perf_counter_ns() - t
                        del fitted
                    timings.append(record)
                completed_blocks += 1
                print("BLOCK_DONE", flush=True)
            assert completed_blocks == 6 and len(timings) == 18
            assert proc.cpu_affinity() == [cpu]
            write_json(out / "completion.json", {
                "status": "PASS", "time_utc": utc(), "complete_timing_pairs": len(timings), "blocks": completed_blocks,
                "cpu_affinity": proc.cpu_affinity(), "threads_after_timing": threads_checked(),
            })
        finally:
            write_csv(out / "timing.csv", timings, TIMING_FIELDS)
    print("DONE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task")
    parser.add_argument("seed", type=int)
    parser.add_argument("backend", choices=BACKENDS)
    parser.add_argument("input", type=Path)
    parser.add_argument("input_sha256")
    parser.add_argument("output", type=Path)
    parser.add_argument("cpu", type=int)
    args = parser.parse_args()
    worker(args.task, args.seed, args.backend, args.input.resolve(), args.input_sha256, args.output.resolve(), args.cpu)

