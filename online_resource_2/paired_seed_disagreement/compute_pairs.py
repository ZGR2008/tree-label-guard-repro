"""Compute fixed-split categorical prediction disagreements. Python standard library only."""

import csv
import gzip
import hashlib
import json
from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from statistics import mean


HERE = Path(__file__).resolve().parent
SEEDS = (20261123, 17, 37, 73, 151)
SPLITS = tuple(range(20261124, 20261129))
COHORTS = {
    "primary": ("primary_predictions.csv.gz", ("Robot", "Wireless", "Accent")),
    "previously_examined": (
        "aux_predictions.csv.gz", ("Banknote", "WDBC", "QSAR", "Glass", "Ionosphere", "Seeds", "Wine")
    ),
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def prediction_sets(filename):
    by_split = defaultdict(lambda: defaultdict(dict))
    with gzip.open(HERE / filename, "rt", encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp)
        required = {"task", "split_seed", "tree_seed", "query_id", "official", "guarded"}
        check(set(reader.fieldnames or ()) == required, f"Unexpected fields: {filename}")
        for row in reader:
            key = (row["task"], int(row["split_seed"]))
            seed = int(row["tree_seed"])
            qid = row["query_id"]
            labels = (row["official"], row["guarded"])
            records = by_split[key][seed]
            check(qid and all(labels) and qid not in records, f"Missing or duplicate prediction: {key}, {seed}, {qid}")
            records[qid] = labels
    return by_split


def serialize_csv(name, rows):
    dest = HERE / name
    temporary = dest.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(float(v), ".14f") if isinstance(v, Fraction) else v for k, v in row.items()})
    temporary.replace(dest)


def summaries(measures):
    stats = {}
    for contrast in ("a", "b"):
        values = measures[contrast]
        for name, func in (("mean", mean), ("min", min), ("max", max)):
            stats[f"{contrast}_{name}_pct"] = func(values)
    return stats


def analyze(cohort, filename, tasks, pair_rows, split_rows, task_rows):
    by_split = prediction_sets(filename)
    expected = {(t, s) for t in tasks for s in ((20261123,) if t == "Banknote" else SPLITS)}
    check(set(by_split) == expected, f"Unexpected partitions in {filename}: {set(by_split) ^ expected}")
    for task in tasks:
        task_values = {"a": [], "b": []}
        query_total = 0
        for split_seed in sorted(s for t, s in expected if t == task):
            by_seed = by_split[(task, split_seed)]
            check(set(by_seed) == set(SEEDS), f"Incomplete tree seeds for {task}/{split_seed}")
            query_ids = by_seed[SEEDS[0]].keys()
            n_queries = len(query_ids)
            check(n_queries > 0 and all(by_seed[s].keys() == query_ids for s in SEEDS),
                  f"Unequal query ID sets for {task}/{split_seed}")
            query_total += n_queries
            key = dict(cohort=cohort, task=task, split_seed=split_seed)
            split_values = {"a": [], "b": []}
            for contrast, comparisons in (("a", [(s, s) for s in SEEDS]), ("b", combinations(SEEDS, 2))):
                for first, second in comparisons:
                    left, right = by_seed[first], by_seed[second]
                    right_column = 1 if contrast == "a" else 0
                    changed = sum(left[q][0] != right[q][right_column] for q in query_ids)
                    rate = Fraction(100 * changed, n_queries)
                    pair_rows.append(dict(**key, comparison=contrast, seed_1=first, seed_2=second,
                                          n_queries=n_queries, n_disagree=changed, disagreement_pct=rate))
                    split_values[contrast].append(rate)
                task_values[contrast].append(mean(split_values[contrast]))
            split_rows.append(dict(**key, n_queries=n_queries, **summaries(split_values)))
        task_stats = summaries(task_values)
        task_rows.append(dict(cohort=cohort, task=task, n_splits=len(task_values["a"]),
                              n_query_appearances=query_total, **task_stats,
                              difference_pp=task_stats["a_mean_pct"] - task_stats["b_mean_pct"]))


def format_value(row, contrast):
    nums = [float(row[f"{contrast}_{stat}_pct"]) for stat in ("mean", "min", "max")]
    return f"{nums[0]:.3f} [{nums[1]:.3f}, {nums[2]:.3f}]"


def readable_tables(task_rows, split_rows):
    lines = ["# 树种子配对预测分歧", "",
             "(a) 为同种子官方版与保护版预测分歧率。(b) 为官方版在不同树种子下的预测分歧率。数值为百分数。", "",
             "划分行给出 5 个 (a) 或 10 个 (b) 比例的均值和范围。任务行给出各划分均值的等权平均和划分均值范围。M 在任务行按划分累加，同一记录可重复出现。"]
    for cohort, title in (("primary", "主分析"), ("previously_examined", "辅助对照（previously examined）")):
        lines.extend(["", f"## {title}", "", "### 任务汇总", "",
                      "| 任务 | 划分数 | M | (a) 均值 [范围] | (b) 均值 [范围] | (a)−(b)，百分点 |",
                      "|---|---:|---:|---:|---:|---:|"])
        for r in task_rows:
            if r["cohort"] == cohort:
                lines.append(f"| {r['task']} | {r['n_splits']} | {r['n_query_appearances']:,} | "
                             f"{format_value(r, 'a')} | {format_value(r, 'b')} | {float(r['difference_pp']):+.3f} |")
        lines.extend(["", "### 逐划分汇总", "", "| 任务 | 数据划分种子 | M | (a) 均值 [范围] | (b) 均值 [范围] |",
                      "|---|---:|---:|---:|---:|"])
        for r in split_rows:
            if r["cohort"] == cohort:
                lines.append(f"| {r['task']} | {r['split_seed']} | {r['n_queries']:,} | {format_value(r, 'a')} "
                             f"| {format_value(r, 'b')} |")
    (HERE / "summary_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    seal = json.loads((HERE / "protocol_seal.json").read_text(encoding="utf-8-sig"))
    digest = hashlib.sha256((HERE / "protocol.md").read_bytes()).hexdigest()
    check(digest == seal["protocol_sha256"].lower(), "Local protocol digest mismatch")
    pair_rows, split_rows, task_rows = [], [], []
    for cohort, (filename, tasks) in COHORTS.items():
        analyze(cohort, filename, tasks, pair_rows, split_rows, task_rows)
    check((len(pair_rows), len(split_rows), len(task_rows)) == (690, 46, 10), "Coverage mismatch")
    serialize_csv("pair_counts.csv", pair_rows)
    serialize_csv("split_summary.csv", split_rows)
    serialize_csv("task_summary.csv", task_rows)
    readable_tables(task_rows, split_rows)
    print(f"{len(pair_rows)} comparisons, {len(split_rows)} splits, {len(task_rows)} tasks")


if __name__ == "__main__":
    main()
