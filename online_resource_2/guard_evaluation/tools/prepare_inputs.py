from __future__ import annotations

import argparse
import csv
import hashlib
import json
import struct
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import sklearn
from sklearn.model_selection import GroupShuffleSplit


PROJECT = Path(__file__).resolve().parent.parent
STUDY = PROJECT / "study"
BEIJING = timezone(timedelta(hours=8))
EXPECTED_PROTOCOL = "f531642e28583e6ff0296ff15d2c7d8fd2be7c5900cd2549f1a5d8cbed2565de"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as output:
        output.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def save_arrays(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as archive:
        np.savez_compressed(archive, **arrays)


def beijing_now():
    return datetime.now(BEIJING).isoformat(timespec="milliseconds")


def source_rows(task, acquisition):
    with ZipFile(PROJECT / acquisition["raw_path"]) as archive:
        with archive.open(acquisition["member"]) as source:
            rows = (line.rstrip(b"\r\n") for line in source if line.strip())
            if task["parser"]["header"]:
                next(rows)
            yield from rows


def source_columns(task, acquisition):
    parser = task["parser"]
    if not parser["header"]:
        return parser["feature_indices"], parser["target_index"]
    with ZipFile(PROJECT / acquisition["raw_path"]) as archive:
        with archive.open(acquisition["member"]) as source:
            header = next(line for line in source if line.strip())
    fields = next(csv.reader([header.decode("utf-8-sig")]))
    columns = [field.strip().strip('"').strip().casefold() for field in fields]
    if len(columns) != task["d"] + 1 or len(set(columns)) != len(columns):
        raise ValueError(f"{task['task']}: unexpected CSV header width or duplicates")
    try:
        feature_indices = [columns.index(name.casefold()) for name in parser["feature_names"]]
        target_index = columns.index(parser["target_name"].casefold())
    except ValueError:
        raise ValueError(f"{task['task']}: CSV header differs from locked schema") from None
    return feature_indices, target_index


def fields(line, task):
    if task["parser"]["separator"] == "comma":
        tokens = line.split(b",")
    else:
        tokens = line.split()
    if len(tokens) != task["d"] + 1:
        raise ValueError(f"{task['task']}: unexpected observation width")
    return tokens


def atom(token):
    return token.strip().strip(b'"').strip()


def predictors(task, acquisition, feature_indices):
    vectors = []
    for row_id, line in enumerate(source_rows(task, acquisition)):
        tokens = fields(line, task)
        try:
            vectors.append([float(atom(tokens[j])) for j in feature_indices])
        except ValueError:
            raise ValueError(f"{task['task']}: nonnumeric predictor in row {row_id}") from None
    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.shape != (task["N"], task["d"]) or not np.isfinite(matrix).all():
        raise ValueError(f"{task['task']}: predictor shape or value differs from locked schema")
    return matrix


def group_keys(matrix):
    result = []
    template = ">" + str(matrix.shape[1]) + "d"
    for row in matrix:
        packed = struct.pack(template, *[0.0 if value == 0.0 else value for value in row])
        result.append(hashlib.sha256(packed).hexdigest())
    return np.array(result, dtype="U64")


def training_labels(task, acquisition, ids, target_index):
    parser = task["parser"]
    mapping = parser["label_map"]
    mode = parser["label_mode"]
    if mode == "ascii_mapping_casefold":
        mapping = {key.casefold(): val for key, val in mapping.items()}
    requested = set(map(int, ids))
    labels = []
    for row_id, line in enumerate(source_rows(task, acquisition)):
        if row_id not in requested:
            continue
        value = atom(fields(line, task)[target_index])
        try:
            if mode == "ascii_integer_identity":
                label = int(value, 10)
            else:
                word = value.decode("ascii")
                label = mapping[word.casefold() if mode == "ascii_mapping_casefold" else word.upper()]
            labels.append(label)
        except (ValueError, KeyError, UnicodeError):
            raise ValueError(f"{task['task']}: unrecognized training label at row {row_id}") from None
    if len(labels) != len(ids):
        raise ValueError(f"{task['task']}: training label length differs from locked allocation")
    return np.asarray(labels, dtype=np.int64)


def checked_design():
    lock = read_json(STUDY / "protocol_lock.json")
    metadata = read_json(STUDY / "metadata.json")
    download = read_json(STUDY / "download_receipt.json")
    assert lock["sha256"] == sha(PROJECT / lock["file"]) == EXPECTED_PROTOCOL
    assert lock["catalog_sha256"] == sha(STUDY / "design_catalog.json")
    assert metadata["protocol_sha256"] == download["protocol_sha256"] == lock["sha256"]
    assert download["target_values_decoded"] == 0 and download["status"] == "PASS"
    assert sklearn.__version__ == "1.7.2"
    assert np.__version__ == "2.5.4"
    sources = {record["task"]: record for record in download["records"]}
    assert set(sources) == set(metadata["tasks"])
    for task_id, acquisition in sources.items():
        task = metadata["tasks"][task_id]
        assert acquisition["status"] == "PASS"
        assert acquisition["raw_path"] == task["raw_path"]
        assert acquisition["requested_url"] == task["download_url"]
        assert acquisition["archive_sha256"] == sha(PROJECT / acquisition["raw_path"])
        assert acquisition["member"].replace("\\", "/").rsplit("/", 1)[-1] == task["required_member_basename"]
    return metadata, sources


def group_stage(metadata, sources):
    seal_path = STUDY / "group_seal.json"
    assert not seal_path.exists()
    assert not (STUDY / "input_seal.json").exists()
    manifest = {}
    tasks = {}
    label_sources = {}
    for task_id, task in metadata["tasks"].items():
        acquisition = sources[task_id]
        feature_indices, target_index = source_columns(task, acquisition)
        matrix = predictors(task, acquisition, feature_indices)
        ids = np.arange(task["N"], dtype=np.int64)
        groups = group_keys(matrix)
        features_path = STUDY / "features" / f"{task_id}.npz"
        save_arrays(features_path, row_id=ids, x_raw=matrix)
        groups_path = STUDY / "groups" / f"{task_id}.npz"
        save_arrays(groups_path, row_id=ids, group_sha256=groups)
        for path in (features_path, groups_path):
            manifest[path.relative_to(PROJECT).as_posix()] = sha(path)
        distinct = len(set(groups))
        tasks[task_id] = {"N": len(ids), "d": matrix.shape[1], "distinct_groups": distinct, "splits": {}}
        for seed in metadata["seeds"]:
            splitter = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
            train, query = next(splitter.split(groups, groups=groups))
            train = np.sort(train).astype(np.int64, copy=False)
            query = np.sort(query).astype(np.int64, copy=False)
            train_groups, query_groups = set(groups[train]), set(groups[query])
            assert not train_groups & query_groups
            assert np.array_equal(np.sort(np.r_[train, query]), ids)
            split_file = STUDY / "splits" / task_id / f"{seed}.npz"
            save_arrays(split_file, train_id=train, query_id=query)
            rel = split_file.relative_to(PROJECT).as_posix()
            manifest[rel] = sha(split_file)
            tasks[task_id]["splits"][str(seed)] = {
                "train_rows": len(train), "query_rows": len(query),
                "train_groups": len(train_groups), "query_groups": len(query_groups),
                "group_overlap": 0, "path": rel, "sha256": manifest[rel],
            }
        label_sources[task_id] = {
            "raw_path": acquisition["raw_path"],
            "archive_sha256": acquisition["archive_sha256"],
            "member": acquisition["member"],
            "member_sha256": acquisition["member_sha256"],
            "N": task["N"],
            "K": task["K"],
            "separator": task["parser"]["separator"],
            "header": task["parser"]["header"],
            "row_width": task["d"] + 1,
            "target_index": target_index,
            "label_mode": task["parser"]["label_mode"],
            "label_map": task["parser"]["label_map"],
        }
        print(task_id, f"{len(ids)} rows, {distinct} distinct predictor groups")
    assert sum(len(t["splits"]) for t in tasks.values()) == 15
    group_seal = {
        "status": "PASS", "sealed_at_beijing": beijing_now(),
        "protocol_sha256": EXPECTED_PROTOCOL, "metadata_sha256": sha(STUDY / "metadata.json"),
        "download_receipt_sha256": sha(STUDY / "download_receipt.json"),
        "scikit_learn_version": sklearn.__version__, "numpy_version": np.__version__,
        "rules": "Zero-based source row order, big-endian binary64 with canonical signed zero, "
                 "SHA-256 group keys, unstratified GroupShuffleSplit(0.5) by group with five preset seeds.",
        "split_count": 15, "target_values_decoded": 0, "tasks": tasks, "files": manifest,
    }
    write_json(seal_path, group_seal)
    label_source_seal = {
        "status": "SEALED_SOURCE_ONLY", "sealed_at_beijing": beijing_now(),
        "protocol_sha256": EXPECTED_PROTOCOL, "group_seal_sha256": sha(seal_path),
        "guard": "Only the independent scorer may decode query truth, after validating the "
                 "complete prediction and execution seal and receiving scoring authorization.",
        "row_ids": metadata["row_ids"],
        "tasks": label_sources, "target_values_decoded": 0,
    }
    write_json(STUDY / "label_source_seal.json", label_source_seal)
    print("GROUP SEAL", sha(seal_path), "; 15 splits; no decoded target values")


def input_stage(metadata, sources):
    group_path = STUDY / "group_seal.json"
    seal = read_json(group_path)
    assert seal["status"] == "PASS" and seal["target_values_decoded"] == 0
    assert seal["split_count"] == 15
    assert seal["protocol_sha256"] == EXPECTED_PROTOCOL
    assert seal["metadata_sha256"] == sha(STUDY / "metadata.json")
    label_sources_path = STUDY / "label_source_seal.json"
    label_sources = read_json(label_sources_path)
    assert label_sources["group_seal_sha256"] == sha(group_path)
    for path, expected in seal["files"].items():
        assert sha(PROJECT / path) == expected
    assert not (STUDY / "input_seal.json").exists()
    manifest = {}
    splits = []
    for task_id, task in metadata["tasks"].items():
        with np.load(STUDY / "features" / f"{task_id}.npz", allow_pickle=False) as source:
            matrix = source["x_raw"]
        for seed in metadata["seeds"]:
            allocation = seal["tasks"][task_id]["splits"][str(seed)]
            with np.load(PROJECT / allocation["path"], allow_pickle=False) as split:
                train, query = split["train_id"], split["query_id"]
            target_index = label_sources["tasks"][task_id]["target_index"]
            y_train = training_labels(task, sources[task_id], train, target_index)
            path = STUDY / "inputs" / task_id / f"{seed}.npz"
            save_arrays(path, x_train_raw=matrix[train], x_query_raw=matrix[query],
                        y_train=y_train, train_id=train, query_id=query)
            with np.load(path, allow_pickle=False) as payload:
                assert set(payload.files) == {"x_train_raw", "x_query_raw", "y_train", "train_id", "query_id"}
                assert np.array_equal(payload["train_id"], train) and np.array_equal(payload["query_id"], query)
                assert len(payload["y_train"]) == len(train)
            rel = path.relative_to(PROJECT).as_posix()
            manifest[rel] = sha(path)
            splits.append({"task": task_id, "seed": seed, "path": rel, "sha256": manifest[rel],
                           "train_rows": len(train), "query_rows": len(query)})
    assert len(splits) == 15
    write_json(STUDY / "input_seal.json", {
        "status": "PASS", "sealed_at_beijing": beijing_now(),
        "protocol_sha256": EXPECTED_PROTOCOL, "group_seal_sha256": sha(group_path),
        "label_source_seal_sha256": sha(label_sources_path),
        "split_count": 15, "decoded_training_label_appearances": sum(row["train_rows"] for row in splits),
        "query_label_appearances_decoded": 0, "label_access_scope": "split-specific training labels only",
        "splits": splits, "files": manifest,
    })
    print("INPUT SEAL", sha(STUDY / "input_seal.json"), "; 15 fitting inputs; no decoded query labels")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cli = argparse.ArgumentParser(description="Prepare R5 locked allocations and split-local fitting inputs.")
    cli.add_argument("stage", choices=("groups", "inputs"))
    execution = cli.parse_args()
    selected, sources = checked_design()
    if execution.stage == "groups":
        group_stage(selected, sources)
    else:
        input_stage(selected, sources)
