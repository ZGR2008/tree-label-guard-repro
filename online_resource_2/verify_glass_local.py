"""Run the unchanged historical Glass verifier from its frozen electronic supplement."""

from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


ORIGINAL_SHA256 = "686e4f1fb9fa12bcf8f81c2f0173c4261769d96ba910d56595ba60341e100179"
FROZEN_GLASS = {
    "five_same_class_records": 5,
    "all_optimal_legal_candidates": 26,
    "exact_impurity_gain": 0,
    "B1_baseline_Gini_in_epsilon_units": 12.5,
    "B1_intervention_Gini": 0,
    "B1_undo_restored_selected_split": True,
    "actual_u_to_v_scale_ratios": 6,
    "strict_2u_weights": 108,
    "archived_2u_changed_predictions": 0,
    "scale_probes_newly_fitted_in_this_check": 0,
}


def run_original(root, entry):
    archive = root / "historical" / "ESM_2.zip"
    if sha256(archive.read_bytes()).hexdigest() != ORIGINAL_SHA256:
        raise ValueError("The historical Online Resource 2 digest changed")
    if entry not in {"verify.py", "verify_glass_local.py"}:
        raise ValueError("Unsupported original verification entry point")
    with TemporaryDirectory(prefix="semicart_historical_") as path:
        temp = Path(path).resolve()
        with ZipFile(archive) as source:
            for member in source.infolist():
                relative = PurePosixPath(member.filename)
                where = (temp / relative).resolve()
                if relative.is_absolute() or not where.is_relative_to(temp):
                    raise ValueError(f"Invalid member in historical archive {member.filename!r}")
            source.extractall(temp)
        environment = dict(os.environ)
        environment.pop("PYTHONOPTIMIZE", None)
        completed = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(temp / entry)], cwd=temp,
            env=environment, check=True, capture_output=True, encoding="utf-8",
        )
    return json.loads(completed.stdout)


def check_glass_record(record):
    if record != FROZEN_GLASS:
        raise ValueError("The recomputed historical Glass record differs from the frozen values")


def check(root):
    record = run_original(root, "verify_glass_local.py")
    check_glass_record(record)
    return {"status": "PASS", **record}


if __name__ == "__main__":
    print(json.dumps(check(Path(__file__).resolve().parent), indent=2))
