"""Refit both native builders on the frozen weighted input at all five tree seeds."""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

from common import BACKENDS, BASELINE, BINDINGS, RESOURCE2, RESOURCE3, csv_rows, gzip_csv, gz_rows, j, save, sha, stamp

PREDICTIONS = ("task", "split_seed", "tree_seed", "query_id", *BACKENDS)
LEDGER = (
    "task", "split_seed", "tree_seed", "backend", "path", "node_id", "n_samples",
    "weighted_mass_hex", "impurity_hex", "pure", "pure_opportunity", "search_entered",
    "guard_interception", "pure_search", "accepted_split", "feature", "threshold_hex", "member_ids",
)
TRAINING = ("task", "split_seed", "train_id", "label", "weight_hex")


def bind(path, digest):
    if not path.is_file() or sha(path) != digest:
        raise ValueError(f"Missing input or wrong SHA-256: {path}")
    return {"path": str(path), "sha256": digest}


def prepare(args):
    resource2 = args.resource2.resolve()
    resource3 = args.resource3.resolve()
    release = (args.seed_evidence or resource2 / "seed_sensitivity").resolve()
    glass = resource3 / "support" / "case_input"
    protocol_path = release / "protocol_lock.json"
    bind(protocol_path, BINDINGS["fixed_protocol_lock_sha256"])
    protocol = j(protocol_path)
    md = bind(release / "protocol.md", protocol["protocol_sha256"])
    assert protocol["status"] == "LOCKED_BEFORE_FITS"
    assert protocol["backends"] == list(BACKENDS) and protocol["tree_seeds"] == [BASELINE, 17, 37, 73, 151]
    prediction_seal = release / "prediction_seal.json"
    bind(prediction_seal, BINDINGS["released_prediction_seal_sha256"])
    released = j(prediction_seal)
    released_inputs = {name: bind(release / name, released["files"][name]) for name in
                       ("unscored_predictions.csv.gz", "node_ledger.csv.gz", "training_labels_weights.csv.gz")}
    r5 = resource2 / "guard_evaluation" / "study" / "run"
    frozen = r5 / "prediction_seal.json"
    bind(frozen, protocol["frozen_inputs"]["R5_prospective_prediction_seal"])
    r5_seal = j(frozen)
    assert r5_seal["status"] == "SEALED" and not r5_seal["query_labels_opened"]
    guard_path = args.guard_extension.resolve()
    guard_digest = args.guard_sha256.lower()
    assert len(bytes.fromhex(guard_digest)) == 32
    guard = bind(guard_path, guard_digest)
    glass_reference = {}
    history_root = args.glass_native_reference.resolve() if args.glass_native_reference else None
    if history_root is not None:
        for backend, folder in zip(BACKENDS, ("factory", "guard"), strict=True):
            digest = BINDINGS["optional_historical_glass"][backend]
            glass_reference[backend] = {
                "tree": bind(history_root / folder / "tree.npz", digest["tree"]),
                "predictions": bind(history_root / folder / "predictions.csv", digest["predictions"]),
            }

    units = []
    for task, splits in protocol["partitions"].items():
        for split in splits:
            if task == "Glass":
                sources = {name: bind(glass / name, digest)
                           for name, digest in BINDINGS["glass_case_files"].items()}
                units.append({"task": task, "split_seed": split, "glass_sources": sources, "reference": glass_reference})
            else:
                stem = f"native/{task}/{split}"
                def frozen_member(name):
                    return bind(r5 / name, r5_seal["files"][name])
                references = {
                    backend: {key: frozen_member(f"{stem}/{backend}/{filename}") for key, filename in
                              (("tree", "tree.npz"), ("predictions", "predictions.npz"))}
                    for backend in BACKENDS
                }
                units.append({"task": task, "split_seed": split,
                              "input": frozen_member(f"{stem}/official/tree_input.npz"),
                              "reference": references})
    assert len(units) == 16
    roots = [resource2, resource3, release]
    if history_root is not None:
        roots.append(history_root)
    return {
        "started_at_beijing": stamp(), "protocol_lock": bind(protocol_path, BINDINGS["fixed_protocol_lock_sha256"]),
        "protocol": md, "tree_seeds": protocol["tree_seeds"], "units": units, "cpu": args.cpu,
        "guard": guard, "official_extension_sha256": BINDINGS["official_extension_sha256"],
        "released_unscored_inputs": released_inputs, "data_roots": [str(root) for root in roots],
        "query_labels_opened": False, "fit_source_sha256": sha(Path(__file__)),
        "native_support_sha256": sha(Path(__file__).with_name("native_support.py")),
    }


def protected_worker(cfg, destination):
    roots = [Path(path) for path in cfg["data_roots"]]
    allowed = {Path(cfg["guard"]["path"]), Path(cfg["released_unscored_inputs"]["unscored_predictions.csv.gz"]["path"])}
    for unit in cfg["units"]:
        source = unit.get("glass_sources") or {"input": unit["input"]}
        allowed.update(Path(info["path"]) for info in source.values())
        for references in unit["reference"].values():
            allowed.update(Path(info["path"]) for info in references.values())

    def restrict(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        if path.is_relative_to(destination):
            return
        flags = args[2]
        if isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
            raise PermissionError(f"Worker writes must stay in its output directory: {path}")
        if path not in allowed and any(path.is_relative_to(root) for root in roots):
            raise PermissionError(f"Worker read outside its declared inputs or unscored references: {path}")

    sys.addaudithook(restrict)


def glass_inputs(np, unit):
    sources = {name: Path(item["path"]) for name, item in unit["glass_sources"].items()}
    for name, path in sources.items():
        bind(path, unit["glass_sources"][name]["sha256"])
    scaler = j(sources["scaler.json"])
    features = scaler["features"]
    train, query = (csv_rows(sources[name]) for name in ("train.csv", "query.csv"))
    assert list(query[0]) == ["row_id", *features]

    def standardize(rows):
        matrix = np.asarray([[float(r[f]) for f in features] for r in rows], dtype=np.float64)
        matrix -= np.asarray(scaler["mean"], dtype=np.float64)
        matrix /= np.asarray(scaler["scale"], dtype=np.float64)
        return matrix

    x, q = standardize(train), standardize(query)
    y = np.asarray([int(row["label"]) for row in train], dtype=np.int64)
    ids, qids = (np.asarray([int(row["row_id"]) for row in rows], dtype=np.int64) for rows in (train, query))
    weight_rows = csv_rows(sources["weights.csv"])
    assert ids.tolist() == [int(row["row_id"]) for row in weight_rows]
    weights = np.asarray([float(row["B1"]) for row in weight_rows], dtype=np.float64)
    result = x, q, y, ids, qids, weights
    for name, values in zip(("x", "q", "y", "ids", "qids", "weights_B1"), result, strict=True):
        assert hashlib.sha256(values.tobytes(order="C")).hexdigest() == BINDINGS["glass_array_sha256"][name], name
    return result


def load_data(np, unit):
    if unit["task"] == "Glass":
        result = glass_inputs(np, unit)
    else:
        source = Path(unit["input"]["path"])
        bind(source, unit["input"]["sha256"])
        with np.load(source, allow_pickle=False) as data:
            result = tuple(data[name] for name in ("x", "q", "y_train", "train_id", "query_id", "weights"))
    x, q, y, ids, qids, w = result
    assert np.isfinite(x).all() and np.isfinite(q).all() and np.isfinite(w).all() and (w > 0).all()
    assert x.dtype == q.dtype == w.dtype == np.dtype("float64")
    assert len(ids) == len(y) == len(x) == len(w) and len(qids) == len(q)
    assert len(set(ids)) == len(ids) and len(set(qids)) == len(qids) and not set(ids)&set(qids)
    return result


def compare_historical(np, unit, kind, arrays, pred, query_ids, same, glass_baseline):
    refs = unit["reference"].get(kind)
    if unit["task"] == "Glass":
        assert query_ids.tolist() == list(glass_baseline)
        assert pred.tolist() == [int(row[kind]) for row in glass_baseline.values()]
    scope = {
        "task": unit["task"], "split_seed": unit["split_seed"], "backend": kind, "tree_seed": BASELINE,
        "predictions_match": True, "all_archived_fields_byte_identical": None, "archived_fields": [],
    }
    if refs is None:
        scope["comparison_scope"] = "released Glass predictions; historical native field arrays supplied separately"
        return scope
    tree_file = Path(refs["tree"]["path"])
    pred_file = Path(refs["predictions"]["path"])
    bind(tree_file, refs["tree"]["sha256"])
    bind(pred_file, refs["predictions"]["sha256"])
    with np.load(tree_file, allow_pickle=False) as old:
        bound = [key for key in old.files if key.startswith(("B1_", "state_"))]
        assert all(key in arrays and same(arrays[key], old[key]) for key in bound)
    if unit["task"] == "Glass":
        archived = csv_rows(pred_file)
        assert query_ids.tolist() == [int(row["row_id"]) for row in archived]
        assert pred.tolist() == [int(row["B1"]) for row in archived]
    else:
        with np.load(pred_file, allow_pickle=False) as old:
            assert same(query_ids, old["query_id"]) and same(pred, old["predictions"])
    return {**scope, "all_archived_fields_byte_identical": True, "archived_fields": bound,
            "archived_tree_file_sha256": refs["tree"]["sha256"], "archived_prediction_file_sha256": refs["predictions"]["sha256"]}


def worker(kind, output):
    import json
    import numpy as np
    from threadpoolctl import threadpool_limits

    from native_support import FIELDS, byte_identical, initialize_worker, native_records, threads_checked, tree_snapshot

    private = output / "run_receipts"
    cfg = j(private / "execution_lock.json")
    assert cfg["fit_source_sha256"] == sha(Path(__file__))
    assert cfg["native_support_sha256"] == sha(Path(__file__).with_name("native_support.py"))
    dest = private / kind
    dest.mkdir()
    protected_worker(cfg, dest)
    DTC, proc, activation, versions = initialize_worker(
        kind, cfg["cpu"], Path(cfg["guard"]["path"]), cfg["guard"]["sha256"], cfg["official_extension_sha256"])
    baseline_path = cfg["released_unscored_inputs"]["unscored_predictions.csv.gz"]
    bind(Path(baseline_path["path"]), baseline_path["sha256"])
    glass_baseline = {int(row["query_id"]): row for row in gz_rows(Path(baseline_path["path"]))
                      if row["task"] == "Glass" and int(row["split_seed"]) == 20261127 and int(row["tree_seed"]) == BASELINE}
    assert len(glass_baseline) == 106
    done = []
    baseline_checks = []
    train_rows, ledger_rows, predictions_rows = [], [], []
    with threadpool_limits(limits=1):
        initial_threads = threads_checked()
        for unit in cfg["units"]:
            task, split = (unit[k] for k in ("task","split_seed"))
            x,q,y,ids,qids,w=load_data(np,unit)
            if kind=="official":
                train_rows.extend({"task":task,"split_seed":split,"train_id":int(i),"label":int(l),"weight_hex":float(z).hex()}
                                  for i,l,z in zip(ids,y,w,strict=True))
            for seed in cfg["tree_seeds"]:
                tree=DTC(random_state=seed,max_depth=None,min_samples_split=2).fit(x,y,sample_weight=w)
                arrays, layout=tree_snapshot(np,tree,FIELDS)
                pred=np.asarray(tree.predict(q))
                assert np.isfinite(arrays["B1_impurity"]).all()
                raw=native_records(arrays,"B1",x,ids,y,w,kind=="guard")
                if seed==BASELINE:
                    baseline_checks.append(compare_historical(np,unit,kind,arrays,pred,qids,byte_identical,glass_baseline))
                dst=dest/"trees"/task/str(split)/(str(seed)+".npz")
                dst.parent.mkdir(parents=True,exist_ok=True)
                with dst.open("xb") as f:
                    np.savez_compressed(f,**arrays)
                for row in raw.values():
                    ledger_rows.append({
                        "task":task,"split_seed":split,"tree_seed":seed,"backend":kind,"path":row["path"],
                        "node_id":row["node"],"n_samples":row["N"],"weighted_mass_hex":row["weight_hex"],
                        "impurity_hex":row["raw_gini_hex"],"pure":row["pure"],
                        "pure_opportunity":int(row["pure"] and row["other_gate"]),"search_entered":row["searched"],
                        "guard_interception":row["guard_intercept"],"pure_search":row["anomalous_search"],
                        "accepted_split":row["actual_split"],"feature":row["feature"],"threshold_hex":row["threshold_hex"],
                        "member_ids":json.dumps(row["members"],separators=(",", ":")),
                    })
                predictions_rows.extend({"task":task,"split_seed":split,"tree_seed":seed,"query_id":int(i),kind:int(p)}
                                        for i,p in zip(qids,pred,strict=True))
                done.append({"task":task,"split_seed":split,"tree_seed":seed,"tree_sha256":sha(dst),
                             "query_count":len(pred),"native_nodes":len(raw),"native_node_layout":layout})
        final_threads=threads_checked()
    assert len(done)==80 and len(baseline_checks)==16
    gzip_csv(dest/"node_ledger.csv.gz",ledger_rows,LEDGER)
    gzip_csv(dest/"unscored_predictions.csv.gz",predictions_rows,("task","split_seed","tree_seed","query_id",kind))
    if kind=="official":
        gzip_csv(dest/"training_labels_weights.csv.gz",train_rows,TRAINING)
    save(dest/"receipt.json",{"status":"PASS","backend":kind,"native_fits":len(done),"activation":activation,
                             "affinity":proc.cpu_affinity(),"initial_threads":initial_threads,"final_threads":final_threads,
                             "finished_at_beijing":stamp(),"runtime_versions":versions,"python_version":sys.version,"baseline_checks":baseline_checks,"fits":done,"query_labels_opened":False})
    print(kind,len(done),"native trees saved",flush=True)


def fit(args):
    import gzip
    import json

    from native_support import THREAD_ENV

    output = args.output.resolve()
    assert not output.exists()
    cfg = prepare(args)
    private, public = output / "run_receipts", output / "evidence"
    execution = private / "execution_lock.json"
    save(execution, cfg)
    try:
        for kind in BACKENDS:
            command = [sys.executable, "-B", "-X", "utf8", str(Path(__file__)), "worker", "--backend", kind, "--output", str(output)]
            completed = subprocess.run(command, env={**os.environ, **THREAD_ENV}, capture_output=True, timeout=150)
            (private / f"{kind}.stdout.log").write_bytes(completed.stdout)
            (private / f"{kind}.stderr.log").write_bytes(completed.stderr)
            save(private / f"{kind}.json", {"backend": kind, "exit_code": completed.returncode})
            if completed.returncode:
                message = completed.stderr.decode("utf8", errors="replace")
                raise RuntimeError(f"{kind} worker failed. See its receipt and log under the output directory.\n{message}")
        public.mkdir()
        for key in ("protocol", "protocol_lock"):
            source = Path(cfg[key]["path"])
            shutil.copyfile(source, public / source.name)
        receipts = {kind: j(private / kind / "receipt.json") for kind in BACKENDS}
        assert all(record["status"] == "PASS" and record["native_fits"] == 80 for record in receipts.values())
        a, b = [gz_rows(private / kind / "unscored_predictions.csv.gz") for kind in BACKENDS]
        paired = []
        keys = PREDICTIONS[:-2]
        for ref, guard in zip(a, b, strict=True):
            assert all(ref[key] == guard[key] for key in keys)
            paired.append({**ref, "guard": guard["guard"]})
        assert len(paired) == 97855
        assert len({tuple(row[key] for key in keys) for row in paired}) == len(paired)
        gzip_csv(public / "unscored_predictions.csv.gz", paired, PREDICTIONS)
        ledger = [row for kind in BACKENDS for row in gz_rows(private / kind / "node_ledger.csv.gz")]
        gzip_csv(public / "node_ledger.csv.gz", ledger, LEDGER)
        shutil.copyfile(private / "official" / "training_labels_weights.csv.gz", public / "training_labels_weights.csv.gz")
        save(public / "baseline_alignment.json", {"status": "PASS", "baseline_tree_seed": BASELINE,
             "comparisons": [row for kind in BACKENDS for row in receipts[kind]["baseline_checks"]]})
        seal = public / "prediction_seal.json"
        key_files = ("baseline_alignment.json", "unscored_predictions.csv.gz", "node_ledger.csv.gz",
                     "training_labels_weights.csv.gz", "protocol.md", "protocol_lock.json")
        lock = j(public / "protocol_lock.json")
        save(seal, {"status": "SEALED", "sealed_at_beijing": stamp(),
             "protocol_lock_sha256": sha(public / "protocol_lock.json"), "execution_lock_sha256": sha(execution),
             "preexisting_scored_archive_sha256": lock["frozen_inputs"]["R5_Online_Resource_2_zip"],
             "native_fits": 160, "partition_seed_pairs": 80, "query_prediction_rows": len(paired),
             "node_ledger_rows": len(ledger), "query_labels_opened_for_this_analysis": False,
             "files": {name: sha(public / name) for name in key_files}})
        matches = {}
        for name, archived in cfg["released_unscored_inputs"].items():
            with gzip.open(archived["path"], "rb") as ref, gzip.open(public / name, "rb") as new:
                matches[name] = ref.read() == new.read()
        report = {"status": "SEALED", "prediction_seal_sha256": sha(seal), "fits": 160,
                  "prediction_rows": len(paired), "node_ledger_rows": len(ledger),
                  "released_uncompressed_csvs_equal": matches,
                  "historical_glass_tree_arrays_checked": set(cfg["units"][0]["reference"]) == set(BACKENDS)}
        save(private / "released_evidence_comparison.json", report)
        print(json.dumps(report, indent=2))
    except BaseException:
        save(private / "technical_failure.json", {"status": "FAIL", "at_beijing": stamp(), "traceback": traceback.format_exc()})
        raise


def main():
    if not __debug__:
        raise RuntimeError("Run without Python optimization to keep integrity checks active.")
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    start = stages.add_parser("fit", help="prepare inputs and run two isolated native workers")
    start.add_argument("--output", type=Path, required=True, help="a new directory for the fitted output")
    start.add_argument("--guard-extension", type=Path, required=True, help="the signed-off or independently built sklearn.tree._tree extension")
    start.add_argument("--guard-sha256", default=BINDINGS["original_guard_extension_sha256"], help="expected digest for the supplied guard binary")
    start.add_argument("--resource2", type=Path, default=RESOURCE2)
    start.add_argument("--resource3", type=Path, default=RESOURCE3)
    start.add_argument("--seed-evidence", type=Path, help="defaults to the seed_sensitivity subdirectory of Resource 2")
    start.add_argument("--glass-native-reference", type=Path, help="optional archived Glass run directory containing factory and guard")
    start.add_argument("--cpu", type=int, default=0)
    child = stages.add_parser("worker", help=argparse.SUPPRESS)
    child.add_argument("--backend", choices=BACKENDS, required=True)
    child.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "fit":
        fit(args)
    else:
        worker(args.backend, args.output.resolve())


if __name__ == "__main__":
    main()
