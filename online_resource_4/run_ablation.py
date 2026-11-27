
"""Locked, source-level restoration subset experiment for one archived Glass case."""

import argparse
import contextlib
import csv
import hashlib
import itertools
import json
import platform
import stat
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath
from time import perf_counter
from unittest.mock import patch
from zipfile import ZipFile

EXPECTED_ARCHIVE_SHA = "ed228abde9662d5c8194cefb7233fe12c46257d9034bee565f2541dfe10ecf7a"
GROUPS = {
    "prng": ("rng",),
    "feature_state": ("features", "constant_slots"),
    "sample_order": ("sample_ids",),
}
ORDER = tuple(
    combination for size in range(4)
    for combination in itertools.combinations(GROUPS, size)
)
FOCUS = "LLR"
ROW_IDS = [104, 113, 111, 108, 105]
CHANGE_IDS = [13, 119, 128]
BEIJING = timezone(timedelta(hours=8))


def stamp():
    return datetime.now(BEIJING).isoformat(timespec="milliseconds")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(payload, file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write("\n")


def file_manifest(directory, exclude):
    return {p.relative_to(directory).as_posix(): sha(p)
            for p in sorted(directory.rglob("*")) if p.is_file() and p.name not in exclude}


def combination_name(components):
    return "none" if not components else ("joint" if len(components)==3 else "+".join(components))


def inspect_archive(path, extract_to=None):
    if sha(path) != EXPECTED_ARCHIVE_SHA:
        raise ValueError("Unexpected Online Resource 3 ZIP digest.")
    with ZipFile(path) as source:
        entries = set()
        for info in source.infolist():
            relative = PurePosixPath(info.filename)
            if (not info.filename.isascii() or relative.is_absolute() or
                    info.filename in entries or ":" in info.filename or "\\" in info.filename
                    or ".." in relative.parts or stat.S_ISLNK(info.external_attr >> 16)):
                raise ValueError(f"Invalid member: {info.filename!r}")
            entries.add(info.filename)
        member_manifest = json.loads(source.read("SHA256.json"))
        assert set(member_manifest) == entries - {"SHA256.json"}
        assert all(hashlib.sha256(source.read(name)).hexdigest() == digest for name,digest in member_manifest.items())
        original_lock = json.loads(source.read("protocol_lock.json"))
        assert original_lock["protocol_sha256"] == member_manifest["protocol.md"]
        assert all(member_manifest["support/"+k] == digest for k,digest in original_lock["inputs"].items())
        if extract_to:
            source.extractall(extract_to)
    return member_manifest


def make_lock(esm3, lock_path):
    members = inspect_archive(esm3)
    write_json(lock_path, {
        "lock_status": "LOCKED_BEFORE_SUBSET_EXECUTION", "locked_at_bjt": stamp(),
        "case": "Glass split 20261127", "target_path": FOCUS, "target_event_reference_one_based": 29,
        "target_ordered_training_row_ids": ROW_IDS, "target_class": 2,
        "target_retained_as_leaf": True, "tree_seed": 20261123,
        "source_package_sha256": EXPECTED_ARCHIVE_SHA,
        "source_members": {n: members[n] for n in (
            "protocol.md", "protocol_lock.json", "whole_tree.py", "run_case.py",
            "support/source_replay.py", "support/libcase.py", "support/sources/environment.json",
            "run/tree_A.json", "run/tree_B.json", "run/tree_C.json", "run/tree_undo.json",
            "run/predictions_sealed.csv", "run/structure_by_path.csv",
        )},
        "executing_script_sha256": sha(Path(__file__)), "groups": GROUPS,
        "combinations": [{"run": combination_name(c), "copied_from_shadow": list(c)} for c in ORDER],
        "controls": [
            "First reproduce original A, B, joint C and undo with the unchanged pinned replay.",
            "Compare their complete node and boundary records to the originals in Online Resource 3.",
            "The no-copy shadow run must reproduce B and the all-copy run must reproduce C.",
        ],
        "assignment_rule": (
            "Build a fresh tree from the same initial data and seed. Hold the registered target as a leaf. "
            "Run reference subtree computations in isolated shadow state. At exit leave original container "
            "identities and the pending outside stack unchanged. Restore chosen mutable components from "
            "the shadow. Retain skip values for the unchosen components before resuming any outside search."
        ),
        "query_endpoint": "Count exact prediction matches against A on all 106 fixed queries. Do not open query labels.",
        "split_endpoint": (
            "Anchor the five outside paths where archived B changes the split definition on the same training "
            "membership relative to A. Require the same path, exact original member set, feature and binary64 "
            "threshold as A for each recovered decision."
        ),
        "cross_validation": "Also report all outside structural decisions and exact later trace matches against A.",
        "minimality_rule": (
            "Inclusion-minimal successful subsets among the eight prespecified combinations. Success requires "
            "106/106 reference predictions and recovery of all five exact anchored outside split definitions."
        ),
    })


def by_path(result):
    return {node["path"]: node for node in result["nodes"]}


def property_key(node):
    return tuple(sorted(node["enter_ids"])), node["feature"], node["threshold"]


def trace_key(node):
    return {k:v for k,v in node.items() if k not in {"event","shadow_event"}}


def compare_archived(original, replay, modes):
    checks = {}
    for mode in modes:
        expected = read_json(original / "run" / ("tree_"+mode+".json"))
        fresh = read_json(replay / ("tree_"+mode+".json"))
        assert fresh == expected, mode
        checks[mode] = {"complete_tree_and_boundary_match": True, "nodes": len(fresh["nodes"])}
    for file in ("predictions_sealed.csv", "all_query_paths.csv", "structure_by_path.csv"):
        with (original / "run" / file).open(newline="",encoding="utf-8") as a, (replay/file).open(newline="",encoding="utf-8") as b:
            assert list(csv.DictReader(a)) == list(csv.DictReader(b)), file
    baseline = read_json(replay/"baseline_receipt.json")
    assert baseline["status"] == "PASS" and baseline["node_total"] == 65 and baseline["queries_matched"] == 106
    assert baseline["collapse_prediction_only"]["changed_ids"] == []
    assert baseline["construction_events_one_based"]["target_B1"] == 29
    return checks


def run_component_tree(whole_tree, data, components, original_shadow):
    chosen = set(components)
    calls = 0
    state_receipt = None

    def selective_restore(engine, frame, outside_stack):
        # The original routine executes the same isolated three-node shadow for all runs.
        # Its joint commit is followed immediately by restoring skip values for unchosen fields.
        # No outside node reads these containers until the assignment below is complete.
        nonlocal calls, state_receipt
        old_rng = engine.state
        old_features = engine.features.copy()
        old_constants = engine.constants.copy()
        old_order = engine.order.copy()
        refs = id(engine.features), id(engine.constants), id(engine.order), id(outside_stack)
        original_receipt = original_shadow(engine, frame, outside_stack)
        if "prng" not in chosen:
            engine.state = old_rng
        if "feature_state" not in chosen:
            engine.features[:] = old_features
            engine.constants[:] = old_constants
        if "sample_order" not in chosen:
            engine.order[:] = old_order
        current = whole_tree.state(engine, outside_stack)
        assert refs == (id(engine.features), id(engine.constants), id(engine.order),id(outside_stack))
        assert current["pending_bottom_to_top"] == original_receipt["before"]["pending_bottom_to_top"]
        assert current["pending_bottom_to_top"] == original_receipt["after"]["pending_bottom_to_top"]
        for group, keys in GROUPS.items():
            expected = original_receipt["after"] if group in chosen else original_receipt["before"]
            assert all(current[key] == expected[key] for key in keys), group
        positions_changed_in_shadow = [
            i for i,(a,b) in enumerate(zip(original_receipt["before"]["sample_ids"],
                                         original_receipt["after"]["sample_ids"],strict=True)) if a != b]
        assert positions_changed_in_shadow and all(frame.start <= i < frame.end for i in positions_changed_in_shadow)
        state_receipt = {
            "chosen_groups": list(components), "before_from_skip": original_receipt["before"],
            "shadow_exit": original_receipt["after"], "actual_exit": current,
            "sample_order_changed_offsets": positions_changed_in_shadow, "target_start": frame.start,
            "target_end": frame.end, "outside_pending_stack_unchanged": True,
            "container_identities_retained": True,
        }
        calls += 1
        # Keep the original formatter and actual recorded node traces.
        original_receipt["after"] = current
        return original_receipt

    with patch.object(whole_tree, "shadow_and_restore", selective_restore):
        result = whole_tree.grow(*data, "C")
    assert calls == 1 and result["overrides"] == 1 and state_receipt is not None
    assert result["boundary"]["exit"] == state_receipt["actual_exit"]
    nodes = by_path(result)
    leaf = nodes[FOCUS]
    assert leaf["feature"] < 0 and leaf["class"] == 2 and not leaf["searched"]
    assert leaf["event"] == 29 and leaf["enter_ids"] == ROW_IDS
    assert not [p for p in nodes if p != FOCUS and p.startswith(FOCUS)]
    return result, state_receipt


def new_replay(esm3, lock_path, directory):
    lock = read_json(lock_path)
    assert lock["executing_script_sha256"] == sha(Path(__file__))
    assert lock["source_package_sha256"] == sha(esm3)
    assert [c["copied_from_shadow"] for c in lock["combinations"]] == [list(c) for c in ORDER]
    assert [c["run"] for c in lock["combinations"]] == [combination_name(c) for c in ORDER]
    assert {k: tuple(v) for k,v in lock["groups"].items()} == GROUPS
    assert lock["target_event_reference_one_based"] == 29 and lock["target_path"] == FOCUS
    assert lock["target_ordered_training_row_ids"] == ROW_IDS
    directory.mkdir(parents=True, exist_ok=False)
    started=stamp()
    try:
        total_time=perf_counter()
        with tempfile.TemporaryDirectory(prefix="glass_restoration_source_") as tmp:
            extracted = Path(tmp)
            members = inspect_archive(esm3, extracted)
            assert all(members[n]==digest for n,digest in lock["source_members"].items())
            prepare(extracted, directory, started, total_time, lock_path)
            assert all(sha(extracted / n) == digest for n,digest in members.items())
        assert sha(esm3) == EXPECTED_ARCHIVE_SHA
    except BaseException:
        import traceback
        write_json(directory/"technical_failure.json", {"status":"FAIL","at_bjt":stamp(),"error":traceback.format_exc()})
        raise
    write_json(directory/"file_hashes.json", file_manifest(directory,{"file_hashes.json"}))
    print((directory/"summary.json").read_text(encoding="utf-8"))


def prepare(source, output, started, total_time, lock_path):
    sys.path.insert(0, str(source))
    import sklearn
    import run_case
    import whole_tree as wt

    assert wt.ROOT == source and Path(run_case.__file__).parent == source
    run_case.verify_inputs()
    reference = output / "original_replay"
    reference.mkdir()
    with (reference/"baseline.stdout.log").open("x",encoding="utf-8") as handle, contextlib.redirect_stdout(handle):
        run_case.baseline(reference)
    with (reference/"intervene.stdout.log").open("x",encoding="utf-8") as handle, contextlib.redirect_stdout(handle):
        run_case.intervene(reference)
    original = compare_archived(source, reference, ("A","B","C","undo"))
    print("Original A/B/C/undo replay matches the frozen case.", flush=True)
    reruns = {mode:read_json(reference/("tree_"+mode+".json")) for mode in ("A","B","C","undo")}
    ref, skip = by_path(reruns["A"]), by_path(reruns["B"])
    ids,qids,x,q,y,weights,_,_ = run_case.inputs()
    inputs = ids,x,y,weights
    ap, bp = [wt.predict_tree(tree,q,qids) for tree in (ref,skip)]
    assert len(ap) == 106 and [i for i in ap if ap[i][0]!=bp[i][0]] == CHANGE_IDS
    anchors = [
        p for p,node in ref.items()
        if not p.startswith(FOCUS) and p in skip
        and sorted(node["enter_ids"])==sorted(skip[p]["enter_ids"])
        and (node["feature"],node["threshold"])!=(skip[p]["feature"],skip[p]["threshold"])
    ]
    assert len(anchors)==5
    tasks = []
    runtime_from_archive=read_json(source/"support/sources/environment.json")
    runtime_fingerprints = {
        n:sha(Path(sklearn.__file__).parent/n) for n in runtime_from_archive["installed_files"] if n.endswith(".pyd")
    }
    write_json(output/"anchors.json", {
        "match":"Identical path, unordered training membership, feature and stored threshold as reference A.",
        "count":len(anchors),
        "anchors":[{"path":p,"training_members":sorted(ref[p]["enter_ids"]),
                    "A_feature":wt.FEATURES[ref[p]["feature"]] if ref[p]["feature"]>=0 else "leaf",
                    "A_feature_index":ref[p]["feature"],"A_threshold":ref[p]["threshold"],
                    "B_feature":wt.FEATURES[skip[p]["feature"]] if skip[p]["feature"]>=0 else "leaf",
                    "B_feature_index":skip[p]["feature"],"B_threshold":skip[p]["threshold"],
                    "A_construction_event":ref[p]["event"],"B_construction_event":skip[p]["event"]} for p in anchors]
    })
    predicting = {}
    ref_other = {p:node for p,node in ref.items() if not p.startswith(FOCUS)}
    ref_later = {p:node for p,node in ref_other.items() if node["event"]>reruns["A"]["boundary"]["after_actual_event"]}
    assert len(ref_later)==34 and len(ref_other)==62
    original_shadow = wt.shadow_and_restore
    for chosen in ORDER:
        name = combination_name(chosen)
        t0 = perf_counter()
        result, evidence = run_component_tree(wt, inputs, chosen, original_shadow)
        tree = by_path(result)
        assert result["boundary"]["entry"] == reruns["A"]["boundary"]["entry"]
        assert result["boundary"]["next_outside_path"] == reruns["A"]["boundary"]["next_outside_path"] == "LR"
        assert result["shadow"]["shadow_nodes"] == reruns["C"]["shadow"]["shadow_nodes"]
        assert evidence["before_from_skip"] == reruns["B"]["boundary"]["exit"]
        assert evidence["shadow_exit"] == reruns["A"]["boundary"]["exit"]
        if not chosen or len(chosen)==3:
            control = "B" if not chosen else "C"
            assert result["nodes"]==reruns[control]["nodes"] and result["boundary"]==reruns[control]["boundary"]
        predictions = wt.predict_tree(tree,q,qids)
        predicting[name]=predictions
        mismatches = [i for i in ap if predictions[i][0]!=ap[i][0]]
        recovered = [p for p in anchors if p in tree and property_key(tree[p])==property_key(ref[p])]
        # Also record structural outcomes outside the target and stronger trace equality, which includes state.
        outside={p:node for p,node in tree.items() if not p.startswith(FOCUS)}
        same_definition=[p for p in ref_other if p in outside and property_key(ref_other[p])==property_key(outside[p])]
        later_same_trace=[p for p in ref_later if p in outside and trace_key(ref_later[p])==trace_key(outside[p])]
        result_summary = {
            "run":name,"copied_from_shadow":list(chosen),"matching_predictions":len(ap)-len(mismatches),"queries":len(ap),
            "disagreeing_query_ids":mismatches,"recovered_anchor_paths":recovered,"recovered_anchors":len(recovered),
            "total_anchors":len(anchors),"outside_reference_definitions_matched":len(same_definition),
            "outside_reference_nodes":len(ref_other),"later_reference_full_traces_matched":len(later_same_trace),
            "later_reference_nodes":len(ref_later),"extra_outside_paths":sorted(set(outside)-set(ref_other)),
            "absent_outside_reference_paths":sorted(set(ref_other)-set(outside)),
            "equal_exit_to_A_by_field":{k:v==reruns["A"]["boundary"]["exit"][k] for k,v in evidence["actual_exit"].items()},
            "node_count":len(tree),"target_leaf_retained":True,
            "joint_success":not mismatches and len(recovered)==len(anchors),
            "seconds":perf_counter()-t0,
        }
        write_json(output/"subsets"/(name+".json"), {"result":result_summary,"state_assignment":evidence,"tree":result})
        tasks.append(result_summary)
    successful=[set(r["copied_from_shadow"]) for r in tasks if r["joint_success"]]
    minimal = [list(k) for k in ORDER if set(k) in successful and not any(s<set(k) for s in successful)]
    with (output/"query_predictions.csv").open("x",encoding="utf-8",newline="") as file:
        writer=csv.writer(file)
        writer.writerow(["row_id","A","B","C","undo",*(t["run"] for t in tasks)])
        cp=wt.predict_tree(by_path(reruns["C"]),q,qids)
        up=wt.predict_tree(by_path(reruns["undo"]),q,qids)
        for i in ap:
            writer.writerow([i,ap[i][0],bp[i][0],cp[i][0],up[i][0],*(predicting[t["run"]][i][0] for t in tasks)])
    write_json(output/"summary.json", {
        "status":"PASS","started_bjt":started,"finished_bjt":stamp(),"seconds":perf_counter()-total_time,
        "source_package_sha256":EXPECTED_ARCHIVE_SHA,"lock_sha256":sha(lock_path),
        "anchors":anchors,"original_controls":original,"trials":tasks,"minimal_successful_subsets":minimal,
        "target":{"path":FOCUS,"event":29,"training_ids":ROW_IDS,"class":2},
        "query_labels_opened":False,"new_native_fits":0,"new_source_replays":12,
        "runtime":{"python":platform.python_version(),"platform":platform.platform(),
                   "numpy":wt.np.__version__,"scikit_learn":sklearn.__version__,
                   "archived_native_dependency_hashes_verified":runtime_fingerprints},
    })


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("lock","run"))
    parser.add_argument("--esm3",type=Path,required=True,help="Frozen ESM_3_R4.zip")
    parser.add_argument("--lock",type=Path,default=Path(__file__).with_name("protocol_lock.json"))
    parser.add_argument("--out",type=Path,default=Path(__file__).with_name("results"))
    args=parser.parse_args()
    if args.stage=="lock":
        make_lock(args.esm3.resolve(),args.lock)
        print("Experiment locked:",sha(args.lock),flush=True)
    else:
        new_replay(args.esm3.resolve(),args.lock.resolve(),args.out.resolve())

