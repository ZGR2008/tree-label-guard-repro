"""Paths and file conventions shared by the fit and score entry points."""

import csv
import gzip
import hashlib
import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESOURCE2 = HERE.parent / "online_resource_2"
RESOURCE3 = HERE.parent / "online_resource_3"
BACKENDS = ("official", "guard")
BASELINE = 20261123
BEIJING = timezone(timedelta(hours=8))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for part in iter(lambda: source.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def stamp():
    return datetime.now(BEIJING).isoformat(timespec="milliseconds")


def j(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def csv_rows(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def gzip_csv(path, rows, fields):
    with path.open("xb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as zipped:
        with io.TextIOWrapper(zipped, encoding="utf8", newline="") as stream:
            out = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            out.writeheader()
            out.writerows(rows)


def gz_rows(path):
    with gzip.open(path,"rt",encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


BINDINGS = j(HERE / "frozen_bindings.json")
