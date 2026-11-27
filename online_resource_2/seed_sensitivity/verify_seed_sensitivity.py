
"""Read-only, standard-library verifier for the fixed five-seed sensitivity evidence."""

import csv
import gzip
import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from fractions import Fraction
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parent
TABLE = ("task","tree_seed","splits","M","official_searches","interceptions","residual","G","H","U","zero_search_splits")
BACKENDS = ("official","guard")
SEED_BASE = 20261123
EPS = 2.0**-52


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda:f.read(1<<20),b""):
            h.update(part)
    return h.hexdigest()


def read_json(name):
    return json.loads((ROOT/name).read_text(encoding="utf-8-sig"))


def records(name, cols=None):
    path=ROOT/name
    stream=gzip.open(path,"rt",encoding="utf8",newline="") if name.endswith(".gz") else path.open(encoding="utf8",newline="")
    with stream:
        rows=csv.DictReader(stream)
        if cols:
            assert tuple(rows.fieldnames)==tuple(cols), (name, rows.fieldnames)
        yield from rows


def member_manifest():
    manifest=read_json("SHA256.json")
    listed={p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file()}-{"SHA256.json"}
    assert listed==set(manifest)
    for name, digest in manifest.items():
        safe=PurePosixPath(name)
        assert name.isascii() and not safe.is_absolute() and ".." not in safe.parts
        assert sha(ROOT/name)==digest, name
    return len(manifest)


def make_index(rows, keys, convert):
    index={}
    for row in rows:
        values=tuple(row[name] if name=="task" or name=="backend" else int(row[name]) for name in keys)
        assert values not in index, values
        index[values]=convert(row)
    return index


def check_definitions(rows, training, expected_groups):
    trees=defaultdict(dict)
    for row in rows:
        unit=(row["task"],int(row["split_seed"]),int(row["tree_seed"]),row["backend"])
        path=row["path"]
        assert set(path)<=set("LR") and path not in trees[unit]
        members=tuple(json.loads(row["member_ids"]))
        assert len(members)==len(set(members))==int(row["n_samples"])>0, (unit,path)
        assert all(isinstance(i,int) for i in members)
        choices=training[unit[0],unit[1]]
        support={choices[i][0] for i in members if choices[i][1]>0}
        impurity=float.fromhex(row["impurity_hex"])
        weight=float.fromhex(row["weighted_mass_hex"])
        assert math.isfinite(impurity) and math.isfinite(weight) and weight>0
        other=len(path)<2147483647 and len(members)>=2
        one=len(support)==1
        old_entry=other and impurity>EPS
        blocked=unit[3]=="guard" and one and old_entry
        entry=old_entry and not blocked
        leaf=int(row["feature"])<0
        accepted=not leaf
        assert entry or not accepted
        derive={
            "pure":one,"pure_opportunity":one and other,"search_entered":entry,
            "guard_interception":blocked,"pure_search":one and entry,"accepted_split":accepted,
        }
        assert all(str(int(outcome))==row[name] for name,outcome in derive.items()), (unit,path,derive)
        assert not (blocked and len(support)>1)
        assert math.isfinite(float.fromhex(row["threshold_hex"]))
        trees[unit][path]=(int(row["node_id"]),set(members),derive)
    assert set(trees)==expected_groups
    counts={}
    for unit,nodes in trees.items():
        assert len(nodes)==len({n[0] for n in nodes.values()})
        assert {n[0] for n in nodes.values()}==set(range(len(nodes)))
        assert set(nodes[""][1])==set(training[unit[0],unit[1]])
        tally=Counter()
        for path,(_id,rows,flags) in nodes.items():
            if path:
                assert path[:-1] in nodes and nodes[path[:-1]][2]["accepted_split"]
            children=[path+s for s in "LR" if path+s in nodes]
            if flags["accepted_split"]:
                assert len(children)==2
                left,right=[nodes[p][1] for p in children]
                assert left.isdisjoint(right) and left|right==rows
            else:
                assert not children
            tally.update({k:int(v) for k,v in flags.items()})
        assert len(nodes)==2*tally["accepted_split"]+1
        counts[unit]={**tally,"nodes":len(nodes)}
    return counts


def verify():
    file_count=member_manifest()
    lock=read_json("protocol_lock.json")
    stamp=read_json("prediction_seal.json")
    scored=read_json("summary.json")
    assert lock["status"]=="LOCKED_BEFORE_FITS"
    assert lock["tree_seeds"]==[SEED_BASE,17,37,73,151]
    assert lock["partitions"]=={"Glass":[20261127],**{task:list(range(20261124,20261129)) for task in ("Robot","WiFi","Accent")}}
    assert lock["backends"]==list(BACKENDS) and lock["planned_partition_seed_pairs"]==80 and lock["planned_native_fits"]==160
    assert lock["protocol_sha256"]==sha(ROOT/"protocol.md")
    assert stamp["status"]=="SEALED" and stamp["native_fits"]==160 and stamp["partition_seed_pairs"]==80
    assert stamp["query_labels_opened_for_this_analysis"] is False
    assert stamp["protocol_lock_sha256"]==sha(ROOT/"protocol_lock.json")==scored["protocol_lock_sha256"]
    assert set(stamp["files"])=={"baseline_alignment.json","unscored_predictions.csv.gz","node_ledger.csv.gz",
                                "training_labels_weights.csv.gz","protocol.md","protocol_lock.json"}
    assert all(sha(ROOT/name)==v for name,v in stamp["files"].items())
    assert scored["prediction_seal_sha256"]==sha(ROOT/"prediction_seal.json")
    assert datetime.fromisoformat(lock["locked_at_beijing"]) < datetime.fromisoformat(stamp["sealed_at_beijing"]) <= datetime.fromisoformat(scored["scoring_began_at_beijing"])
    assert scored["status"]=="PASS"

    pairs={(task,split) for task,splits in lock["partitions"].items() for split in splits}
    units={(t,s,b) for t,s in pairs for b in lock["tree_seeds"]}
    labels=make_index(records("query_labels.csv.gz"),("task","split_seed","query_id"),lambda r:int(r["label"]))
    train=make_index(records("training_labels_weights.csv.gz"),("task","split_seed","train_id"),
                     lambda r:(int(r["label"]),float.fromhex(r["weight_hex"])))
    query_ids, training, source_labels=defaultdict(set),defaultdict(dict),{}
    for (task,split,qid),label in labels.items():
        query_ids[task,split].add(qid)
        assert source_labels.setdefault((task,qid),label)==label
    for (task,split,tid),(label,weight) in train.items():
        assert math.isfinite(weight) and weight>0
        assert source_labels.setdefault((task,tid),label)==label
        training[task,split][tid]=(label,weight)
    assert set(query_ids)==set(training)==pairs
    assert all(qids.isdisjoint(training[key]) for key,qids in query_ids.items())
    assert len(labels)==scored["query_appearances_per_tree_seed"]==19571

    vocabulary={key:{label for label,_ in rows.values()} for key,rows in training.items()}
    audit=defaultdict(Counter)
    used=defaultdict(set)
    for row in records("unscored_predictions.csv.gz",("task","split_seed","tree_seed","query_id","official","guard")):
        task, split, seed, qid = row["task"], int(row["split_seed"]), int(row["tree_seed"]), int(row["query_id"])
        key=(task,split,seed)
        assert key in units and qid not in used[key]
        used[key].add(qid)
        y=labels[task,split,qid]
        a,b=int(row["official"]),int(row["guard"])
        assert a in vocabulary[task,split]
        assert b in vocabulary[task,split]
        c=audit[key]
        c["M"]+=1
        c["correct_official"]+=(a==y)
        c["correct_guard"]+=(b==y)
        if a!=b:
            c["changed"]+=1
            if b==y:
                c["G"]+=1
            elif a==y:
                c["H"]+=1
            else:
                c["U"]+=1
    assert set(used)==units and all(ids==query_ids[key[:2]] for key,ids in used.items())
    assert sum(map(len,used.values()))==stamp["query_prediction_rows"]==scored["pooled_pairs_across_tree_seeds"]==97855

    nodes=check_definitions(records("node_ledger.csv.gz"),training,{(*k,b) for k in units for b in BACKENDS})
    assert sum(c["nodes"] for c in nodes.values())==stamp["node_ledger_rows"]
    calculated={}
    gz_counts=Counter()
    for key,c in audit.items():
        assert c["correct_guard"]-c["correct_official"]==c["G"]-c["H"]
        assert c["changed"]==c["G"]+c["H"]+c["U"]
        official,guard=(nodes[*key,b] for b in BACKENDS)
        d={
            **{x:c[x] for x in ("M","correct_official","correct_guard","G","H","U","changed")},
            "official_opportunities":official["pure_opportunity"],"guard_opportunities":guard["pure_opportunity"],
            "official_searches":official["pure_search"],"interceptions":guard["guard_interception"],"residual":guard["pure_search"],
            "official_accepted_splits":official["accepted_split"],"guard_accepted_splits":guard["accepted_split"],
            "official_all_searches":official["search_entered"],"guard_all_searches":guard["search_entered"],
            "official_nodes":official["nodes"],"guard_nodes":guard["nodes"],
        }
        assert d["residual"]==0
        calculated[key]=d
        if d["official_searches"]==0:
            gz_counts[key[0],key[2]]+=1
    seen=set()
    for r in records("split_metrics.csv"):
        key=(r["task"],int(r["split_seed"]),int(r["tree_seed"]))
        expected=calculated[key]
        assert key not in seen
        seen.add(key)
        assert all(int(r[f])==v for f,v in expected.items())
        assert math.isclose(float(r["delta_pp"]),float(Fraction(100*(expected["G"]-expected["H"]),expected["M"])),abs_tol=1e-14)
    assert seen==units

    compare=read_json("baseline_reference_checks.json")
    assert compare["status"]=="PASS" and compare["tree_seed"]==SEED_BASE and compare["validated_partitions"]==16
    assert compare["source_archive_sha256"]==lock["frozen_inputs"]["R5_Online_Resource_2_zip"]
    baseline=set()
    for frozen in compare["reference_counts"]:
        key=(frozen["task"],frozen["split_seed"],SEED_BASE)
        assert key not in baseline and frozen["matches_archived_counters"] is True
        baseline.add(key)
        assert all(calculated[key][c]==v for c,v in frozen["expected"].items())
    assert baseline=={(*p,SEED_BASE) for p in pairs}
    glass=calculated["Glass",20261127,SEED_BASE]
    assert [glass[key] for key in ("M","correct_official","correct_guard","G","H","U","official_searches",
                                 "interceptions","residual","official_nodes","guard_nodes")]==[106,75,76,2,1,3,3,3,0,65,59]
    baseline_arr=read_json("baseline_alignment.json")
    assert baseline_arr["status"]=="PASS" and baseline_arr["baseline_tree_seed"]==SEED_BASE
    align=baseline_arr["comparisons"]
    assert all(x["all_archived_fields_byte_identical"] and x["predictions_match"] for x in align)
    assert len(align)==32 and {(r["task"],r["split_seed"],r["backend"])for r in align}=={(*p,b)for p in pairs for b in BACKENDS}

    totals={}
    ranges={}
    for t,splits in lock["partitions"].items():
        for seed in lock["tree_seeds"]:
            agg=Counter()
            for split in splits:
                agg.update(calculated[t,split,seed])
            agg.update({"zero_search_splits":gz_counts[t,seed],"splits":len(splits)})
            totals[t,seed]=agg
        summaries=[totals[t,s] for s in lock["tree_seeds"]]
        delta=[float(Fraction(100*(p["G"]-p["H"]),p["M"])) for p in summaries]
        ranges[t]={
            "delta_pp":[min(delta),max(delta)],
            "official_search_range":[min(p["official_searches"] for p in summaries),max(p["official_searches"] for p in summaries)],
            "guard_interception_range":[min(p["interceptions"] for p in summaries),max(p["interceptions"] for p in summaries)],
            "residual_guard_searches":sum(p["residual"] for p in summaries),
            "zero_search_splits_over_all_5_tree_seeds":sum(p["zero_search_splits"] for p in summaries),
        }
    for name,fields in (("table_s5.csv",TABLE),("task_seed_accuracy.csv",("task","tree_seed","M","correct_official","correct_guard","delta_pp"))):
        checked=set()
        for row in records(name,fields):
            k=(row["task"],int(row["tree_seed"]))
            assert k not in checked
            checked.add(k)
            total=totals[k]
            for f in fields[2:]:
                expected=total[f] if f!="delta_pp" else float(Fraction(100*(total["G"]-total["H"]),total["M"]))
                assert (int(row[f])==expected) if f!="delta_pp" else math.isclose(float(row[f]),expected,abs_tol=1e-14)
        assert checked==set(totals)
    assert ranges==scored["limits_by_task"]
    return {"status":"PASS","manifest_payloads_verified":file_count,"partition_seed_pairs":len(units),
            "native_trajectories":len(nodes),"prediction_pairs":sum(map(len,used.values())),"baseline_partitions":len(baseline),
            "table_s5_rows":len(totals),"fits_performed_by_this_verifier":0,"task_ranges":ranges}


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("This verifier requires assertions. Run without optimization.")
    print(json.dumps(verify(),ensure_ascii=False,indent=2))

