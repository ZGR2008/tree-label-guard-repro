
"""Read-only preflight for the frozen Semi-CART native backends."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import struct
import subprocess
import sys
import sysconfig
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "study"
REFERENCE = ROOT / "reference_assets"
HISTORY = Path(os.environ.get("SEMICART_NATIVE_REFERENCE", REFERENCE / "native")).resolve()
BUILD = HISTORY / "native_build"
PROSPECTIVE = Path(os.environ.get("SEMICART_EVENT_REFERENCE", REFERENCE / "events")).resolve()
SOURCES = Path(os.environ.get("SEMICART_SOURCE_REFERENCE", REFERENCE / "sources")).resolve()
SKLEARN_WHEEL = SOURCES / "scikit_learn-1.7.2-cp313-cp313-win_amd64.whl"
SEMICART_WHEEL = SOURCES / "semicart-1.0.0-py3-none-any.whl"
CYTHON_ROOT = BUILD / "tools" / "cython-3.1.3"
CYTHON_WHEEL = BUILD / "tools" / "cython-3.1.3-cp313-cp313-win_amd64.whl"
BACKENDS = ("official", "control", "guard")
THREAD_ENV = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONUTF8": "1",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value, *, exclusive=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if exclusive else "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")


def initialize_worker(kind, cpu):
    import numpy
    import psutil

    proc = psutil.Process()
    allowed = proc.cpu_affinity()
    if cpu not in allowed:
        raise RuntimeError(f"Locked logical CPU {cpu} is outside {allowed}")
    proc.cpu_affinity([cpu])
    assert proc.cpu_affinity() == [cpu]
    sys.path.insert(0, str(BUILD))
    import backend

    activation = backend.activate("factory" if kind == "official" else kind)
    sys.path.insert(0, str(SEMICART_WHEEL))
    import semicart
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    assert semicart.__version__ == "1.0.0"
    assert semicart.__file__.replace("/", "\\").startswith(str(SEMICART_WHEEL) + "\\")
    assert all(os.environ.get(key) == value for key, value in THREAD_ENV.items())
    return numpy, proc, semicart, StandardScaler, DecisionTreeClassifier, activation, allowed


def threads_checked():
    from threadpoolctl import threadpool_info

    pools = threadpool_info()
    if not pools or any(p["num_threads"] != 1 for p in pools):
        raise RuntimeError(f"Expected single-thread numerical libraries, observed {pools}")
    return pools


def probe(kind, cpu):
    from threadpoolctl import threadpool_limits

    np, proc, semicart, _, _, activation, allowed = initialize_worker(kind, cpu)
    with threadpool_limits(limits=1):
        loaded_pools = threads_checked()
        assert proc.cpu_affinity() == [cpu]
        report = {
            "backend": kind,
            "activation": activation,
            "allowed_before_pin": allowed,
            "cpu_affinity": proc.cpu_affinity(),
            "threadpools": loaded_pools,
            "semicart_path": semicart.__file__,
            "semicart_version": semicart.__version__,
            "model_fits": 0,
        }
    print(json.dumps(report, ensure_ascii=False))


def pe_machine(path):
    with path.open("rb") as handle:
        assert handle.read(2) == b"MZ"
        handle.seek(0x3C)
        offset = struct.unpack("<I", handle.read(4))[0]
        handle.seek(offset)
        assert handle.read(4) == b"PE\x00\x00"
        machine = struct.unpack("<H", handle.read(2))[0]
    assert machine == 0x8664, path
    return "0x8664 AMD64"


def validate_preflight():
    import psutil

    expected_params = read_json(SOURCES / "environment.json")
    history_lock = read_json(HISTORY / "run" / "execution_lock.json")
    assert sha(Path(sys.executable)) == expected_params["python"]["sha256"]
    expected_versions = {
        "numpy": "2.5.4", "scipy": "1.18.1", "scikit-learn": "1.7.2",
        "joblib": "1.6.0", "threadpoolctl": "3.8.0", "psutil": "7.1.3",
    }
    assert platform.python_version() == "3.13.2" and struct.calcsize("P") == 8
    versions = {name: importlib.metadata.version(name) for name in expected_versions}
    assert versions == expected_versions, versions
    assert sha(SKLEARN_WHEEL) == expected_params["official_wheel"]["sha256"]
    assert sha(SEMICART_WHEEL) == history_lock["wheel"]
    assert sha(BUILD / "unit_receipt.json") == history_lock["unit_receipt"]
    assert read_json(BUILD / "unit_receipt.json")["status"] == "PASS"
    files = [
        "guard_io.py", "fit_worker.py", "run_paired.py", "node_diagnosis.py",
        "native_build/backend.py", "native_build/purity_guard.diff",
    ]
    pinned_files = {name: sha(HISTORY / name) for name in files}
    pinned_files["replay_kernel.py"] = sha(PROSPECTIVE / "replay_kernel.py")
    for name, digest in pinned_files.items():
        assert digest == (history_lock["replay_kernel"] if name == "replay_kernel.py" else history_lock["files"][name]), name

    # Import Cython from the archived unpacked build-tool directory without changing the venv.
    sys.path.insert(0, str(CYTHON_ROOT))
    import Cython

    assert Cython.__version__ == "3.1.3"
    assert Path(Cython.__file__).is_relative_to(CYTHON_ROOT)
    with ZipFile(CYTHON_WHEEL) as zipped:
        assert Path(Cython.__file__).read_bytes() == zipped.read("Cython/__init__.py")

    builds = {}
    for kind in ("control", "guard"):
        build = read_json(BUILD / kind / "build_success.json")
        commands_file = BUILD / kind / "build_1" / "commands.json"
        commands = read_json(commands_file)
        pinned_path = BUILD / kind / ("_tree" + sysconfig.get_config_var("EXT_SUFFIX"))
        assert sha(pinned_path) == build["pyd_sha256"] == history_lock["binaries"][kind]
        assert sha(BUILD / build["compiled_source"]) == commands["source_sha256"] == build["source_sha256"]
        assert set(("/O2", "/fp:precise", "/MD", "/DNDEBUG")).issubset(commands["cl"])
        assert "/DEBUG" not in commands["link"] and "profile=False" in commands["cython"]
        assert commands["cython_version"] == Cython.__version__
        builds[kind] = {
            "binary": str(pinned_path), "sha256": sha(pinned_path), "machine": pe_machine(pinned_path),
            "source_sha256": build["source_sha256"], "build_receipt_sha256": sha(BUILD / kind / "build_success.json"),
            "commands_file": str(commands_file), "commands_sha256": sha(commands_file), "commands": commands,
            "profile": False, "ndebug": True, "compiled_in_this_study": False,
        }
    cc, gc = (builds[k]["commands"] for k in ("control", "guard"))
    assert cc["compiler_path"].casefold() == gc["compiler_path"].casefold()
    assert cc["vc_tools"] == gc["vc_tools"] == "14.51.36231"
    assert cc["sdk"] == gc["sdk"]
    assert cc["cl"][1:-2] == gc["cl"][1:-2]
    compiler = Path(cc["compiler_path"])
    assert compiler.is_file()
    banner = subprocess.run([str(compiler), "/Bv"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20)
    compiler_stdout = banner.stdout.decode("mbcs", errors="replace")
    compiler_stderr = banner.stderr.decode("mbcs", errors="replace")
    combined_banner = compiler_stdout + compiler_stderr
    assert "19.51.36256" in combined_banner and "x64" in combined_banner, combined_banner

    probe_cpu = min(psutil.Process().cpu_affinity())
    probes = {}
    log_dir = STUDY / "preflight"
    log_dir.mkdir(parents=True, exist_ok=True)
    for kind in BACKENDS:
        command = [sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()), "probe", kind, str(probe_cpu)]
        out = subprocess.run(command, env={**os.environ, **THREAD_ENV},
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=90)
        (log_dir / (kind + ".stdout.log")).write_bytes(out.stdout)
        (log_dir / (kind + ".stderr.log")).write_bytes(out.stderr)
        report = json.loads(out.stdout) if out.returncode == 0 else {}
        if out.returncode:
            raise RuntimeError(f"{kind} backend probe exited {out.returncode}; see {log_dir}")
        assert report["cpu_affinity"] == [probe_cpu]
        reported_path = Path(report["activation"]["path"])
        actual = sha(reported_path)
        assert report["activation"]["sha256"] == actual == history_lock["binaries"]["factory" if kind == "official" else kind]
        if kind == "official":
            official_member = "sklearn/tree/" + reported_path.name
            with ZipFile(SKLEARN_WHEEL) as zipped:
                assert reported_path.read_bytes() == zipped.read(official_member)
                for relative, expected in expected_params["installed_files"].items():
                    if relative.endswith(".pyd"):
                        continue
                    source_file = reported_path.parents[1] / relative
                    assert sha(source_file) == expected["sha256"], relative
            report["byte_identical_to_official_wheel_member"] = True
        report["machine"] = pe_machine(reported_path)
        report["command"] = command
        probes[kind] = report
    return {
        "status": "PASS", "utc": utc(), "model_fits": 0,
        "interpreter": str(Path(sys.executable).resolve()), "python_sha256": sha(Path(sys.executable)),
        "python_version": sys.version, "py_debug_config": sysconfig.get_config_var("Py_DEBUG"),
        "has_gettotalrefcount": hasattr(sys, "gettotalrefcount"), "platform": platform.platform(),
        "runtime_versions": versions, "logical_processor_count": psutil.cpu_count(logical=True),
        "physical_core_count": psutil.cpu_count(logical=False), "locked_cpu": probe_cpu,
        "memory_bytes": psutil.virtual_memory().total, "thread_environment": THREAD_ENV,
        "recorded_environment": {"path": str(SOURCES / "environment.json"), "sha256": sha(SOURCES / "environment.json")},
        "official_wheel": {"path": str(SKLEARN_WHEEL), "sha256": sha(SKLEARN_WHEEL)},
        "semicart_wheel": {"path": str(SEMICART_WHEEL), "sha256": sha(SEMICART_WHEEL), "version": "1.0.0"},
        "cython": {"path": str(CYTHON_ROOT), "wheel": str(CYTHON_WHEEL), "sha256": sha(CYTHON_WHEEL), "version": Cython.__version__},
        "msvc": {"compiler": str(compiler), "sha256": sha(compiler), "msvc_tools": cc["vc_tools"],
                 "sdk_recorded": cc["sdk"], "command": [str(compiler), "/Bv"], "banner_exit_code": banner.returncode,
                 "stdout": compiler_stdout, "stderr": compiler_stderr, "compilation_performed": False,
                 "banner_only": True},
        "archived_builds": builds, "backends": probes,
        "archived_execution_lock": {"path": str(HISTORY / "run" / "execution_lock.json"),
                                    "sha256": sha(HISTORY / "run" / "execution_lock.json"), "reused_files": pinned_files},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    modes = parser.add_subparsers(required=True, dest="mode")
    modes.add_parser("check")
    child = modes.add_parser("probe")
    child.add_argument("kind", choices=BACKENDS)
    child.add_argument("cpu", type=int)
    args = parser.parse_args()
    if args.mode == "probe":
        probe(args.kind, args.cpu)
    else:
        record = validate_preflight()
        write_json(STUDY / "environment.json", record)
        print(json.dumps({k: record[k] for k in ("status", "locked_cpu", "runtime_versions", "model_fits")}, ensure_ascii=False))

