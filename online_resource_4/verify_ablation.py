
"""Independently check the recorded Glass ablation using only the standard library."""

import argparse
import csv
import hashlib
import io
import itertools
import json
import struct
from datetime import datetime
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

FOCUS = "LLR"
FEATURE_LABELS = ("RI","Na","Mg","Al","Si","K","Ca","Ba","Fe")
DIRECT_SKIP_IDS = [13, 119, 128]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_manifest(path, filename):
    spec=read_json(path/filename)
    disk={p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file()}-{filename}
    assert disk==set(spec), (set(spec)-disk,disk-set(spec))
    for name, expected in spec.items():
        member=PurePosixPath(name)
        assert name.isascii() and not member.is_absolute() and ".." not in member.parts
        assert digest(path/name)==expected, name
    return len(spec)


def read_archived_rows(z, name):
    return list(csv.DictReader(io.StringIO(z.read(name).decode("utf-8"))))


def scaled(rows, scaler, hash_key):
    # Compute the componentwise binary64 transform and round to binary32 for tree traversal.
    checksum=hashlib.sha256()
    data={}
    for row in rows:
        uid=int(row["row_id"])
        assert uid not in data
        x=[]
        for feature,m,s in zip(scaler["features"],scaler["mean"],scaler["scale"],strict=True):
            value=(float(row[feature])-m)/s
            checksum.update(struct.pack("<d",value))
            x.append(struct.unpack("<f",struct.pack("<f",value))[0])
        data[uid]=x
    assert checksum.hexdigest()==scaler[hash_key]
    return data


def index(tree):
    output={n["path"]:n for n in tree["nodes"]}
    assert len(output)==len(tree["nodes"])
    return output


def route(tree, x):
    path=""
    visited=[]
    while True:
        node=tree[path]
        visited.append(path)
        if node["feature"]<0:
            return node["class"],visited
        value=x[node["feature"]]
        path+="L" if value<=float.fromhex(node["threshold"]) else "R"


def check_membership(tree, records_by_id):
    routed={path:[] for path in tree}
    for row, x in records_by_id.items():
        for p in route(tree, x)[1]:
            routed[p].append(row)
    for path, ids in routed.items():
        assert sorted(ids)==sorted(tree[path]["enter_ids"]), path
        assert len(ids)>0


def cut(node):
    return sorted(node["enter_ids"]), node["feature"], node["threshold"]


def trace(node):
    return {k:v for k,v in node.items() if k not in {"event","shadow_event"}}


PUBLIC_ESM3_SHA256 = "9a42b8e169bf5407be6007f9ed017494613a602e315f5575c5a94e1299442f46"


def check_source(source, supplied_sha256, lock):
    historical_sha256 = lock["source_package_sha256"]
    assert supplied_sha256 in (historical_sha256, PUBLIC_ESM3_SHA256), "Unexpected Online Resource 3 ZIP digest"
    names = source.namelist()
    manifest = json.loads(source.read("SHA256.json"))
    assert len(set(names))==len(names) and set(names)==set(manifest)|{"SHA256.json"}
    assert all(hashlib.sha256(source.read(name)).hexdigest()==expected for name,expected in manifest.items())
    historical = json.loads(source.read("protocol_lock.json"))
    assert manifest["protocol.md"]==historical["protocol_sha256"]
    redacted = {}
    if supplied_sha256==PUBLIC_ESM3_SHA256:
        public = json.loads(source.read("PUBLIC_PROVENANCE.json"))
        assert public["historical_archive_sha256"]==historical_sha256
        redacted = public["redacted_members"]
        assert set(redacted)=={'protocol_lock.json', 'score/score.json', 'support/case_input/provenance.json', 'support/sources/environment.json'}
    locked = {"support/"+name:expected for name,expected in historical["inputs"].items()}
    assert not any(name in locked and locked[name]!=expected for name,expected in lock["source_members"].items())
    locked.update(lock["source_members"])
    for name,expected in locked.items():
        if name in redacted:
            assert redacted[name]["historical_sha256"]==expected
            expected=redacted[name]["public_sha256"]
        assert manifest[name]==expected, name
    return "journal archive" if not redacted else "public archive with path metadata substitutions"


def check(root, result, esm3):
    outer_manifest_count=0
    if (root/"SHA256.json").is_file():
        outer_manifest_count=check_manifest(root,"SHA256.json")
    result_files=check_manifest(result,"file_hashes.json")
    lock=read_json(root/"protocol_lock.json")
    assert lock["locked_at_bjt"] <= read_json(result/"summary.json")["started_bjt"]
    supplied_sha256=digest(esm3)
    assert lock["executing_script_sha256"]==digest(root/"run_ablation.py")
    assert lock["target_path"]==FOCUS and lock["target_event_reference_one_based"]==29
    with ZipFile(esm3) as source:
        source_kind=check_source(source,supplied_sha256,lock)
        archived={k:json.loads(source.read("run/tree_"+k+".json")) for k in ("A","B","C","undo")}
        original_pred=read_archived_rows(source,"run/predictions_sealed.csv")
        record_query=read_archived_rows(source,"support/case_input/query.csv")
        record_train=read_archived_rows(source,"support/case_input/train.csv")
        scaler=json.loads(source.read("support/case_input/scaler.json"))
        weights={int(r["row_id"]):float(r["B1"]) for r in read_archived_rows(source,"support/case_input/weights.csv")}
    assert len(weights)==108 and all(v>0 for v in weights.values())
    assert all("label" not in r for r in record_query)
    xq=scaled(record_query,scaler,"query_matrix_sha256")
    xt=scaled(record_train,scaler,"training_matrix_sha256")
    labels={int(r["row_id"]):int(r["label"]) for r in record_train}
    assert len(xq)==106 and len(xt)==108 and not set(xq)&set(xt)
    target_ids=lock["target_ordered_training_row_ids"]
    assert target_ids==[104,113,111,108,105] and all(labels[i]==2 and weights[i]>0 for i in target_ids)
    base={k:index(tree) for k,tree in archived.items()}
    controls={"A":65,"B":63,"C":63,"undo":65}
    for original in controls:
        rerun=read_json(result/"original_replay"/("tree_"+original+".json"))
        assert rerun==archived[original] and len(index(rerun))==controls[original]
        check_membership(index(rerun),xt)

    anchors=[p for p,n in base["A"].items() if not p.startswith(FOCUS) and p in base["B"]
             and cut(n)[0]==cut(base["B"][p])[0] and cut(n)[1:]!=cut(base["B"][p])[1:]]
    assert len(anchors)==5
    anchor_file=read_json(result/"anchors.json")
    assert anchor_file["count"]==5 and [r["path"] for r in anchor_file["anchors"]]==anchors
    for rec in anchor_file["anchors"]:
        path=rec["path"]
        a,b=base["A"][path],base["B"][path]
        assert rec["A_feature_index"]==a["feature"] and rec["B_feature_index"]==b["feature"]
        assert rec["A_feature"]==(FEATURE_LABELS[a["feature"]] if a["feature"]>=0 else "leaf")
        assert rec["B_feature"]==(FEATURE_LABELS[b["feature"]] if b["feature"]>=0 else "leaf")
        assert rec["A_threshold"]==a["threshold"] and rec["B_threshold"]==b["threshold"]
        assert rec["A_construction_event"]==a["event"] and rec["B_construction_event"]==b["event"]
        assert rec["training_members"]==sorted(a["enter_ids"])==sorted(b["enter_ids"])
    ref={k:{i:route(tree,x)[0] for i,x in xq.items()} for k,tree in base.items()}
    assert [i for i in xq if ref["A"][i]!=ref["B"][i]]==DIRECT_SKIP_IDS
    assert ref["A"]==ref["C"]==ref["undo"]
    for row in original_pred:
        i=int(row["row_id"])
        assert all(int(row[k])==ref[k][i] for k in controls)
    reference_outside={p:n for p,n in base["A"].items() if not p.startswith(FOCUS)}
    later={p:n for p,n in reference_outside.items() if n["event"]>archived["A"]["boundary"]["after_actual_event"]}
    assert len(later)==34 and len(reference_outside)==62
    manifest_pred=records(result/"query_predictions.csv")
    recorded={int(row["row_id"]):row for row in manifest_pred}
    assert len(recorded)==len(manifest_pred)==len(xq)
    assert all(int(recorded[i][name])==ref[name][i] for name in controls for i in xq)
    assert lock["groups"]=={"prng":["rng"],"feature_state":["features","constant_slots"],"sample_order":["sample_ids"]}
    subsets=list(itertools.chain.from_iterable(itertools.combinations(lock["groups"],r) for r in range(4)))
    assert len(lock["combinations"])==len(subsets)==8
    assert [tuple(v["copied_from_shadow"]) for v in lock["combinations"]]==subsets
    all_trials=[]
    for spec, subset in zip(lock["combinations"],subsets,strict=True):
        name=spec["run"]
        assert name==("none" if not subset else ("joint" if len(subset)==3 else "+".join(subset)))
        holder=read_json(result/"subsets"/(name+".json"))
        tree_raw=holder["tree"]
        tree=index(tree_raw)
        row=holder["result"]
        leaf=tree[FOCUS]
        assert len(tree)==63 and leaf["feature"]<0 and leaf["class"]==2
        assert leaf["event"]==29 and leaf["forced"] is True and leaf["searched"] is False
        assert leaf["enter_ids"]==target_ids
        assert tree_raw["overrides"]==1 and sum(n["forced"] for n in tree.values())==1
        assert not [p for p in tree if p!=FOCUS and p.startswith(FOCUS)]
        assert tree_raw["shadow"]["shadow_nodes"]==archived["C"]["shadow"]["shadow_nodes"]
        for only_name,control in (("none","B"),("joint","C")):
            if name==only_name:
                assert tree_raw["nodes"]==archived[control]["nodes"] and tree_raw["boundary"]==archived[control]["boundary"]
        check_membership(tree,xt)
        expected_preds={i:route(tree,x)[0] for i,x in xq.items()}
        assert all(int(recorded[i][name]) == v for i,v in expected_preds.items())
        changes=[i for i in xq if expected_preds[i]!=ref["A"][i]]
        recovered=[a for a in anchors if a in tree and cut(tree[a])==cut(base["A"][a])]
        matching_later=[p for p,n in later.items() if p in tree and trace(tree[p])==trace(n)]
        assert row["disagreeing_query_ids"]==changes and row["matching_predictions"]==106-len(changes)
        assert row["recovered_anchor_paths"]==recovered and row["recovered_anchors"]==len(recovered)
        assert row["later_reference_full_traces_matched"]==len(matching_later)
        assert row["joint_success"]==(not changes and len(recovered)==5)
        actual=holder["state_assignment"]["actual_exit"]
        before=holder["state_assignment"]["before_from_skip"]
        shadow=holder["state_assignment"]["shadow_exit"]
        assert actual==tree_raw["boundary"]["exit"]
        assert tree_raw["boundary"]["entry"]==archived["A"]["boundary"]["entry"]
        assert tree_raw["boundary"]["next_outside_path"]=="LR"
        assert before==archived["B"]["boundary"]["exit"]
        assert shadow==archived["A"]["boundary"]["exit"]
        assert all(x["pending_bottom_to_top"]==before["pending_bottom_to_top"] for x in (actual,shadow))
        for group,keys in lock["groups"].items():
            assert all(actual[key]==(shadow if group in subset else before)[key] for key in keys)
        order_delta=[j for j,(a,b) in enumerate(zip(before["sample_ids"],shadow["sample_ids"],strict=True)) if a!=b]
        assert order_delta==holder["state_assignment"]["sample_order_changed_offsets"]
        assert all(leaf["start"]<=j<leaf["end"] for j in order_delta)
        all_trials.append(row)
    success=[set(r["copied_from_shadow"]) for r in all_trials if r["joint_success"]]
    minimal=[list(s) for s in subsets if set(s) in success and not any(v<set(s) for v in success)]
    summary=read_json(result/"summary.json")
    assert summary["status"]=="PASS" and summary["trials"]==all_trials and summary["minimal_successful_subsets"]==minimal
    assert summary["anchors"]==anchors and summary["source_package_sha256"]==lock["source_package_sha256"]
    assert summary["lock_sha256"]==digest(root/"protocol_lock.json")
    assert datetime.fromisoformat(lock["locked_at_bjt"]) < datetime.fromisoformat(summary["started_bjt"]) <= datetime.fromisoformat(summary["finished_bjt"])
    assert not summary["query_labels_opened"] and summary["new_native_fits"]==0 and summary["new_source_replays"]==12
    return {"status":"PASS","archive_members_verified":outer_manifest_count,"result_members_verified":result_files,
            "original_control_sizes":controls,"queries":len(xq),"anchored_outside_cuts":anchors,
            "validated_subsets":len(subsets),"minimal_successful_subsets":minimal,
            "outcomes":[[r["run"],r["matching_predictions"],r["recovered_anchors"],r["later_reference_full_traces_matched"]] for r in all_trials],
            "fits_performed_by_this_verifier":0,"source_archive_kind":source_kind,
            "source_archive_sha256":supplied_sha256,"historical_source_archive_sha256":lock["source_package_sha256"]}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--esm3",type=Path,required=True)
    root=Path(__file__).resolve().parent
    parser.add_argument("--results",type=Path,default=root/"results")
    args=parser.parse_args()
    print(json.dumps(check(root,args.results.resolve(),args.esm3.resolve()),ensure_ascii=False,indent=2))
