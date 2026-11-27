"""Score the five-seed evidence after verifying its prediction seal."""

import argparse
import csv
import io
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

from common import BINDINGS, RESOURCE2, csv_rows, gzip_csv, gz_rows, j, save, sha, stamp


TABLE = ("task","tree_seed","splits","M","official_searches","interceptions","residual","G","H","U","zero_search_splits")
ENDPOINTS = ("M","correct_official","correct_guard","G","H","U","changed","delta_pp","official_opportunities",
             "guard_opportunities","official_searches","interceptions","residual","official_accepted_splits",
             "guard_accepted_splits","official_nodes","guard_nodes","official_all_searches","guard_all_searches")


def csv_table(path, rows, columns):
    with path.open("x", encoding="utf8", newline="") as out:
        wr=csv.DictWriter(out,fieldnames=columns,lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


def csv_member(zipfile, name):
    return list(csv.DictReader(io.StringIO(zipfile.read(name).decode("utf-8-sig"))))


def open_labels_after_seal(evidence, resource2, expected_sha, execution_lock):
    stamp_path = evidence / "prediction_seal.json"
    assert sha(stamp_path) == expected_sha
    seal = j(stamp_path)
    assert seal["status"] == "SEALED" and seal["native_fits"] == 160 and seal["partition_seed_pairs"] == 80
    assert seal["query_labels_opened_for_this_analysis"] is False
    assert seal["protocol_lock_sha256"] == sha(evidence / "protocol_lock.json") == BINDINGS["fixed_protocol_lock_sha256"]
    if execution_lock is None:
        assert expected_sha == BINDINGS["released_prediction_seal_sha256"], "A new run requires its execution lock."
    else:
        assert seal["execution_lock_sha256"] == sha(execution_lock)
    names = {"baseline_alignment.json", "unscored_predictions.csv.gz", "node_ledger.csv.gz",
             "training_labels_weights.csv.gz", "protocol.md", "protocol_lock.json"}
    assert set(seal["files"]) == names
    assert all(sha(evidence / name) == seal["files"][name] for name in names)
    tick = stamp()
    assert datetime.fromisoformat(tick) >= datetime.fromisoformat(seal["sealed_at_beijing"])
    assert j(evidence / "protocol_lock.json")["frozen_inputs"]["R5_Online_Resource_2_zip"] == seal["preexisting_scored_archive_sha256"]

    # The released scoring inputs have the same bytes as the original supplemental members.
    # Only this stage opens them.
    labels_path = resource2 / "guard_evaluation" / "study" / "labels_for_recount.csv"
    metrics_path = resource2 / "guard_evaluation" / "study" / "split_metrics.csv"
    historical = resource2 / "historical" / "ESM_2.zip"
    for path, name in ((labels_path, "r5_labels_sha256"), (metrics_path, "r5_split_metrics_sha256"),
                       (historical, "historical_or2_sha256")):
        assert sha(path) == BINDINGS[name], path
    records = csv_rows(labels_path)
    hist_baseline = csv_rows(metrics_path)
    truth={(r["task"],int(r["row_id"])):int(r["label"]) for r in records}
    baseline={}
    for row in hist_baseline:
        c={
            "M":"M","correct_official":"correct_A","correct_guard":"correct_B","G":"G","H":"H","U":"U","changed":"changed",
            "official_opportunities":"opp_A","guard_opportunities":"opp_B","official_searches":"pure_A",
            "interceptions":"stop_B","residual":"residual_B","official_accepted_splits":"accepted_A",
            "guard_accepted_splits":"accepted_B","official_nodes":"nodes_A","guard_nodes":"nodes_B",
        }
        baseline[row["task"],int(row["seed"])]={key:int(row[old]) for key,old in c.items()}
    with ZipFile(historical) as archive:
        def target(name):
            return [row for row in csv_member(archive,"native/"+name) if row["task"]=="Glass" and row["seed"]=="20261127"]
        glasstruth=target("paired_predictions.csv")
        correctness,=target("split_accuracy.csv")
        structure,=target("split_mechanism.csv")
        nodes=target("node_ledger.csv")
    truth.update({("Glass",int(r["row_id"])):int(r["truth"]) for r in glasstruth})
    assert len(glasstruth)==106 and len(baseline)==15
    base={
        col:int(correctness[orig]) for col,orig in (("M","M"),("correct_official","A_correct"),("correct_guard","B_correct"),
                                                    ("G","G"),("H","H"),("U","U"),("changed","changed"))
    }
    for new,orig in (
        ("official_searches","A_anomalous"),("interceptions","B_intercept"),("residual","B_residual"),
        ("official_all_searches","A_search"),("guard_all_searches","B_search"),
        ("official_nodes","A_nodes"),("guard_nodes","B_nodes"),
    ):
        base[new]=int(structure[orig])
    for role,arch in (("official","factory"),("guard","guard")):
        relevant=[r for r in nodes if r["backend"]==arch]
        base[role+"_opportunities"]=sum(int(r["pure"])*int(r["other_gate"]) for r in relevant)
        base[role+"_accepted_splits"]=sum(int(r["actual_split"]) for r in relevant)
    baseline["Glass",20261127]=base
    return seal,truth,baseline,tick


def metrics(records):
    counters=Counter({"M":0,"correct_official":0,"correct_guard":0,"G":0,"H":0,"U":0,"changed":0})
    for a,b,y in records:
        correct_a=a==y
        correct_b=b==y
        counters.update({
            "M":1,"correct_official":correct_a,"correct_guard":correct_b,
            "G":not correct_a and correct_b,"H":correct_a and not correct_b,
            "U":not correct_a and not correct_b and a!=b,"changed":a!=b,
        })
    assert counters["changed"]==counters["G"]+counters["H"]+counters["U"]
    assert counters["correct_guard"]-counters["correct_official"]==counters["G"]-counters["H"]
    return {**counters,"delta_pp":100*(counters["G"]-counters["H"])/counters["M"]}


def score(evidence, output, resource2, expected_sha, execution_lock):
    seal,truth,baseline,opened=open_labels_after_seal(evidence, resource2, expected_sha, execution_lock)
    lock=j(evidence/"protocol_lock.json")
    index_fields=["task","split_seed","tree_seed"]
    predictions=gz_rows(evidence/"unscored_predictions.csv.gz")
    assert len(predictions)==seal["query_prediction_rows"]
    assert all(set(row)=={"task","split_seed","tree_seed","query_id","official","guard"} for row in predictions)
    grouped=defaultdict(list)
    labels={}
    for row in predictions:
        task,split,seed = row["task"],int(row["split_seed"]),int(row["tree_seed"])
        qid=int(row["query_id"])
        label=truth[task,qid]
        labels[task,split,qid]=label
        grouped[task,split,seed].append((int(row["official"]),int(row["guard"]),label))
    assert len(labels)==19571 and len(grouped)==80
    ledger=defaultdict(Counter)
    node_rows=gz_rows(evidence/"node_ledger.csv.gz")
    assert len(node_rows)==seal["node_ledger_rows"]
    for node in node_rows:
        id_=(node["task"],int(node["split_seed"]),int(node["tree_seed"]),node["backend"])
        c=ledger[id_]
        c.update({"nodes":1,"opportunities":int(node["pure_opportunity"]),"searches":int(node["pure_search"]),
                  "interceptions":int(node["guard_interception"]),"accepted":int(node["accepted_split"]),
                  "any_search":int(node["search_entered"])})
    assert len(ledger)==160
    split_metrics=[]
    expected_records=[]
    for task,splits in lock["partitions"].items():
        for split in splits:
            for seed in lock["tree_seeds"]:
                idx=(task,split,seed)
                a,b=(ledger[*idx,k] for k in ("official","guard"))
                assert a["interceptions"]==0 and b["searches"]==0
                assert a["nodes"]==2*a["accepted"]+1 and b["nodes"]==2*b["accepted"]+1
                result={
                    "task":task,"split_seed":split,"tree_seed":seed,**metrics(grouped[idx]),
                    "official_opportunities":a["opportunities"],"guard_opportunities":b["opportunities"],
                    "official_searches":a["searches"],"interceptions":b["interceptions"],"residual":b["searches"],
                    "official_accepted_splits":a["accepted"],"guard_accepted_splits":b["accepted"],
                    "official_nodes":a["nodes"],"guard_nodes":b["nodes"],
                    "official_all_searches":a["any_search"],"guard_all_searches":b["any_search"],
                }
                if seed==20261123:
                    expected_record=baseline[task,split]
                    assert all(result[col]==v for col,v in expected_record.items()), (idx,result,expected_record)
                    expected_records.append({"task":task,"split_seed":split,
                        "native_reference":"original native all-node guard" if task=="Glass" else "original prospective native guard",
                        "expected":expected_record,"matches_archived_counters":True})
                split_metrics.append(result)
    table_s5=[]
    accuracy=[]
    for task,splits in lock["partitions"].items():
        for seed in lock["tree_seeds"]:
            current=[r for r in split_metrics if r["task"]==task and r["tree_seed"]==seed]
            assert len(current)==len(splits)
            count={key:sum(r[key] for r in current) for key in ("M","official_searches","interceptions","residual","G","H","U")}
            table_s5.append({"task":task,"tree_seed":seed,"splits":len(splits),**count,
                             "zero_search_splits":sum(r["official_searches"]==0 for r in current)})
            score={key:sum(r[key] for r in current) for key in ("correct_official","correct_guard")}
            accuracy.append({"task":task,"tree_seed":seed,"M":count["M"],**score,
                             "delta_pp":100*(count["G"]-count["H"])/count["M"]})
    limit={}
    for task in lock["partitions"]:
        summaries=[r for r in table_s5 if r["task"]==task]
        delta=[r["delta_pp"] for r in accuracy if r["task"]==task]
        limit[task]={
            "delta_pp":[min(delta),max(delta)],
            "official_search_range":[min(r["official_searches"] for r in summaries),max(r["official_searches"] for r in summaries)],
            "guard_interception_range":[min(r["interceptions"] for r in summaries),max(r["interceptions"] for r in summaries)],
            "residual_guard_searches":sum(r["residual"] for r in summaries),
            "zero_search_splits_over_all_5_tree_seeds":sum(r["zero_search_splits"] for r in summaries),
        }
    assert len(table_s5)==len(accuracy)==20 and len(expected_records)==16
    output.mkdir(parents=True, exist_ok=False)
    gzip_csv(output/"query_labels.csv.gz", [
        {"task":task,"split_seed":split,"query_id":i,"label":label}
        for (task,split,i),label in labels.items()
    ],("task","split_seed","query_id","label"))
    csv_table(output/"split_metrics.csv",split_metrics,(*index_fields,*ENDPOINTS))
    csv_table(output/"table_s5.csv",table_s5,TABLE)
    csv_table(output/"task_seed_accuracy.csv",accuracy,("task","tree_seed","M","correct_official","correct_guard","delta_pp"))
    save(output/"baseline_reference_checks.json",{"status":"PASS","tree_seed":20261123,"validated_partitions":16,
                                                  "source_archive_sha256":lock["frozen_inputs"]["R5_Online_Resource_2_zip"],"reference_counts":expected_records})
    save(output/"summary.json",{
        "status":"PASS","protocol_lock_sha256":sha(evidence/"protocol_lock.json"),"prediction_seal_sha256":expected_sha,
        "scoring_began_at_beijing":opened,"scoring_finished_at_beijing":stamp(),
        "query_appearances_per_tree_seed":len(labels),"pooled_pairs_across_tree_seeds":len(predictions),
        "original_reference_partitions_matched":16,"native_fits":160,"limits_by_task":limit,
    })
    print(json.dumps({"status":"PASS","task_ranges":limit,"table_s5":table_s5,"accuracy":accuracy,
                      "baseline_glass":expected_records[0]},ensure_ascii=False))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without Python optimization to keep integrity checks active.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource2", type=Path, default=RESOURCE2)
    parser.add_argument("--evidence", type=Path, help="unscored evidence, defaulting to the released seed-sensitivity directory")
    parser.add_argument("--execution-lock", type=Path, help="required for a new run")
    parser.add_argument("--expect-seal", default=BINDINGS["released_prediction_seal_sha256"],
                        help="the independently reviewed prediction-seal digest")
    parser.add_argument("--output", type=Path, required=True, help="new destination for scored tables")
    args = parser.parse_args()
    evidence = (args.evidence or args.resource2 / "seed_sensitivity").resolve()
    score(evidence, args.output.resolve(), args.resource2.resolve(), args.expect_seal, args.execution_lock)
