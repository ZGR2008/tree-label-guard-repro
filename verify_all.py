"""Run the public offline entry points from a portable checkout."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CHECKS = (
    ("online_resource_2", "verify.py", ()),
    ("online_resource_2", "verify_glass_local.py", ()),
    ("online_resource_2", "verify_paired_disagreement.py", ()),
    ("online_resource_3", "verify_case.py", ()),
    ("online_resource_4", "verify_ablation.py", ("--esm3", "../online_resource_3/ESM_3_public.zip")),
)


def check(directory, script, args=()):
    env = os.environ.copy()
    env.pop("PYTHONOPTIMIZE", None)
    p = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", script, *args],
        cwd=ROOT / directory, env=env, capture_output=True, encoding="utf-8",
    )
    if p.returncode:
        raise RuntimeError(f"{script} exited with {p.returncode}\n{p.stderr}")
    receipt = json.loads(p.stdout)
    if receipt.get("status") != "PASS":
        raise ValueError(f"{script} returned an unexpected receipt")
    return {"exit_code": p.returncode, "status": receipt["status"], "receipt": receipt}


def main():
    results = {script: check(directory, script, args) for directory, script, args in CHECKS}
    results["verify_seed_sensitivity.py"] = check(
        "online_resource_2/seed_sensitivity", "verify_seed_sensitivity.py"
    )
    print(json.dumps({"status": "PASS", "checks": results}, indent=2))


if __name__ == "__main__":
    main()

