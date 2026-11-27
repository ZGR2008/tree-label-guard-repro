"""Build an isolated native A0 and a single-guard B from the installed sklearn 1.7.2 source."""
import argparse
import difflib
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import urllib.request
import zipfile
from datetime import datetime, timezone

import numpy
import sklearn


BASE = Path(__file__).resolve().parent
TREE = Path(sklearn.__file__).resolve().parent / "tree"
SOURCE = TREE / "_tree.pyx"
CYTHON_WHEEL = "cython-3.1.3-cp313-cp313-win_amd64.whl"
CYTHON_HASH = "00264cafcc451dcefc01eaf29ed5ec150fb73af21d4d21105d97e9d829a53e99"
CYTHON_REGISTRY = "https://pypi.org/pypi/Cython/3.1.3/json"
PROTOCOL_SHA = "701b236da764563b796670ceebbf421aa1eddd24df9b225f38c11d83c860f36d"

HELPERS = """cdef inline bint _guard_valid_weights(const float64_t[:] weights) noexcept nogil:
    cdef intp_t i
    cdef bint has_positive = False
    if weights is None:
        return True
    for i in range(weights.shape[0]):
        if not isfinite(weights[i]) or weights[i] < 0:
            return False
        has_positive |= weights[i] > 0
    return has_positive


cdef inline bint _guard_single_label(
    const float64_t[:, ::1] targets, const intp_t[::1] members,
    intp_t start, intp_t end,
) noexcept nogil:
    # Splitter.init removes zero-weight rows. The caller validated all input weights.
    cdef intp_t p
    cdef float64_t first
    if start == end:
        return False
    first = targets[members[start], 0]
    for p in range(start + 1, end):
        if targets[members[p], 0] != first:
            return False
    return True


"""

DOMAIN = """        # Restrict this research guard to the frozen dense, single-output classifier.
        from ._splitter import BestSplitter
        from ._criterion import Gini
        cdef bint enable_support_guard = (
            type(splitter) is BestSplitter and type(splitter.criterion) is Gini
            and tree.n_outputs == 1 and not splitter.with_monotonic_cst
            and _guard_valid_weights(sample_weight)
        )

"""
CALL = """                if not is_leaf and enable_support_guard:
                    is_leaf = _guard_single_label(y, splitter.samples, start, end)

"""
TEST_API = """
def _guard_test_support(labels, weights):
    # Linked only in the test binary, never in either timed backend.
    targets = np.ascontiguousarray(labels, dtype=np.float64).reshape(-1, 1)
    if weights is None:
        active = np.arange(targets.shape[0], dtype=np.intp)
    else:
        weights = np.ascontiguousarray(weights, dtype=np.float64)
        if weights.shape != (targets.shape[0],):
            raise ValueError("weights and labels must align")
        active = np.ascontiguousarray(np.flatnonzero(weights != 0), dtype=np.intp)
    valid = _guard_valid_weights(weights)
    return (True if valid else False), (True if valid and _guard_single_label(targets, active, 0, active.size) else False)
"""

def now():
    return datetime.now(timezone.utc).isoformat()

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def json_new(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def exact_replace(source, before, after, expect=1):
    if source.count(before) != expect:
        raise ValueError("Unexpected source shape: " + before[:70])
    return source.replace(before, after, 1)

def patch(source):
    source = exact_replace(source, "from libc.math cimport isnan\n", "from libc.math cimport isnan, isfinite\n")
    source = exact_replace(source, "cdef class DepthFirstTreeBuilder(TreeBuilder):", HELPERS + "cdef class DepthFirstTreeBuilder(TreeBuilder):")
    source = exact_replace(source, "        # Recursive partition (without actual recursion)\n", DOMAIN + "        # Recursive partition (without actual recursion)\n", expect=2)
    marker = "                if not is_leaf:\n                    splitter.node_split("
    return exact_replace(source, marker, CALL + marker)

def ensure_tools():
    tools = BASE / "tools"
    tools.mkdir(exist_ok=True)
    whl = tools / CYTHON_WHEEL
    if not whl.exists():
        with urllib.request.urlopen(CYTHON_REGISTRY, timeout=45) as resp:
            info = json.load(resp)
        url = next(x for x in info["urls"] if x["filename"] == CYTHON_WHEEL)
        assert url["digests"]["sha256"] == CYTHON_HASH and url["url"].startswith("https://files.pythonhosted.org/")
        with urllib.request.urlopen(url["url"], timeout=60) as resp:
            content = resp.read()
        assert hashlib.sha256(content).hexdigest() == CYTHON_HASH
        with whl.open("xb") as f:
            f.write(content)
        json_new(tools / "origin.json", {"at": now(), "registry": CYTHON_REGISTRY,
                                         "file": url["url"], "sha256": CYTHON_HASH})
    assert sha(whl) == CYTHON_HASH
    extracted = tools / "cython-3.1.3"
    if not extracted.exists():
        destination = extracted.resolve()
        with zipfile.ZipFile(whl) as z:
            assert z.testzip() is None
            for name in z.namelist():
                assert (destination / name).resolve().is_relative_to(destination)
            z.extractall(destination)
    return extracted

def vc_environment():
    cmdfile = BASE / "read_toolchain.cmd"
    setup = os.environ.get("SEMICART_VC_SETUP")
    if not setup or not Path(setup).is_absolute() or not Path(setup).is_file():
        raise ValueError("Set SEMICART_VC_SETUP to the recorded MSVC setup script")
    p = subprocess.run(["cmd.exe", "/d", "/c", cmdfile.name], cwd=BASE, check=True, capture_output=True)
    env = os.environ.copy()
    for line in p.stdout.decode("mbcs", errors="replace").splitlines():
        if "=" in line and not line.startswith("="):
            k, v = line.split("=", 1)
            env[k.upper()] = v
    assert shutil.which("cl.exe", path=env["PATH"])
    return env

def compile_one(kind, source, tools, vsenv):
    variant = BASE / kind
    variant.mkdir(exist_ok=True)
    if (variant/"build_success.json").exists():
        assert sha(variant/("_tree"+sysconfig.get_config_var("EXT_SUFFIX"))) == json.loads((variant/"build_success.json").read_text())["pyd_sha256"]
        return
    attempt = variant / ("build_" + str(len(list(variant.glob("build_[0-9]*")))+1))
    attempt.mkdir()
    source_tree = attempt / "sklearn" / "tree"
    source_tree.mkdir(parents=True)
    for pkg in [source_tree.parent, source_tree]:
        (pkg/"__init__.py").write_text("", encoding="utf8")
    shutil.copyfile(TREE/"_tree.pxd", source_tree/"_tree.pxd")
    pyx = source_tree/"_tree.pyx"
    pyx.write_text(source, encoding="utf8", newline="\n")
    cpp = attempt/"_tree.cpp"
    obj = attempt/"_tree.obj"
    pyd = variant/("_tree"+sysconfig.get_config_var("EXT_SUFFIX"))
    python_base = Path(sys.base_prefix)
    args = ["-X","language_level=3","-X","boundscheck=False","-X","wraparound=False",
            "-X","initializedcheck=False","-X","nonecheck=False","-X","cdivision=True","-X","profile=False"]
    cython = [sys.executable,"-B","-m","cython","--cplus","--module-name","sklearn.tree._tree",
              "--shared=sklearn._cyutility","-I",str(TREE.parent.parent),"-I",str(numpy.__path__[0].parent if isinstance(numpy.__path__[0], Path) else Path(numpy.__path__[0]).parent),
              *args,"-o",str(cpp),str(pyx)]
    cl = shutil.which("cl.exe", path=vsenv["PATH"])
    linker = shutil.which("link.exe", path=vsenv["PATH"])
    cc = [cl, "/nologo","/c","/O2","/fp:precise","/MD","/EHsc","/std:c++17","/bigobj","/utf-8",
          "/DNDEBUG","/DNPY_NO_DEPRECATED_API=NPY_1_7_API_VERSION","/I"+str(python_base/"include"),
          "/I"+numpy.get_include(), "/Fo"+str(obj), str(cpp)]
    ld = [linker,"/nologo","/DLL","/INCREMENTAL:NO","/OPT:REF","/OPT:ICF","/OUT:"+str(pyd),
          "/IMPLIB:"+str(attempt/"_tree.lib"),"/LIBPATH:"+str(python_base/"libs"),str(obj),"python313.lib"]
    env=vsenv.copy()
    env["PYTHONPATH"]=str(tools)
    env["PYTHONDONTWRITEBYTECODE"]="1"
    t0=now()
    json_new(attempt/"commands.json",{"time":t0,"cython":cython,"cl":cc,"link":ld,
        "source_sha256":sha(pyx),"release_source_sha256":sha(SOURCE),
        "numpy_include":numpy.get_include(),"release_pyd_sha256":sha(next(TREE.glob("_tree*.pyd"))),
        "compiler_path":cl,"vc_tools":env.get("VCTOOLSVERSION"),"python":sys.version,
        "cython":cython, "cython_version":"3.1.3", "sdk":env.get("WINDOWSSDKVERSION")})
    for name, cmd in [("cython", cython), ("cl", cc), ("link", ld)]:
        with (attempt/(name+".log")).open("wb") as log:
            p=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,cwd=attempt)
        if p.returncode:
            json_new(attempt/"error.json",{"phase":name,"exit_code":p.returncode,"time":now()})
            raise RuntimeError(str(attempt/(name+".log")))
    json_new(variant/"build_success.json",{"time":now(),"compiled_source":str(pyx.relative_to(BASE)),
        "source_sha256":sha(pyx),"pyd_sha256":sha(pyd),"log_dir":str(attempt.relative_to(BASE))})

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("variants",nargs="*",choices=["control","guard","audit"])
    options=ap.parse_args()
    assert sha(BASE.parent/"protocol.md")==PROTOCOL_SHA and (BASE.parent/"protocol_lock.json").is_file()
    assert sklearn.__version__=="1.7.2" and sys.version_info[:3]==(3,13,2)
    source=SOURCE.read_text(encoding="utf8")
    altered=patch(source)
    diff="".join(difflib.unified_diff(source.splitlines(keepends=True),altered.splitlines(keepends=True),
                                      fromfile="sklearn-1.7.2/sklearn/tree/_tree.pyx",tofile="guard/sklearn/tree/_tree.pyx"))
    diffpath=BASE/"purity_guard.diff"
    if diffpath.exists(): assert diffpath.read_text(encoding="utf8")==diff
    else: diffpath.write_text(diff,encoding="utf8",newline="\n")
    tools=ensure_tools()
    vsenv=vc_environment()
    sources={"control":source,"guard":altered,"audit":altered+TEST_API}
    for name in options.variants:
        compile_one(name,sources[name],tools,vsenv)

if __name__=="__main__":
    main()
