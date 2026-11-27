"""Verify original and privacy-edited Online Resource 2 member identities."""

import csv
from hashlib import sha256
import json
from pathlib import PurePosixPath
import re

ARCHIVE_SHA256 = "c112cfd8f51f3ab3b8e9532e9841adc7f317a8c0dcc99208da52586a30a6b890"
MEMBER_DIGESTS_SHA256 = "838012e9fc5ce59f120bc5a5a94e79f809d2c3eb7fc3a46182c9396049f9385e"
MEMBER_DIGESTS = "ORIGINAL_MEMBER_DIGESTS.csv"
PUBLIC_DERIVATIONS = "PUBLIC_DERIVATIONS.json"

STATIC_EDITS = {
    "README.md": "public release documentation",
    "verify.py": "portable checks for original and public member identity",
    "r5/prospective_guard_protocol.md": "workspace name replaced in protocol prose",
    "r5/tools/lock_protocol.py": "workspace name replaced in protocol prose template",
    "r5/tools/native_preflight.py": "historical input paths made configurable",
    "r5/provenance/guard_io.py": "historical input paths made configurable",
    "r5/provenance/native_build/build_native.py": "local toolchain setup made configurable",
    "r5/provenance/native_build/read_toolchain.cmd": "local toolchain setup made configurable",
    "r5/study/environment.json": "host paths and localized compiler output in runtime metadata",
}


def derivation_reason(name):
    if name in STATIC_EDITS:
        return STATIC_EDITS[name]
    if (re.fullmatch(r"r5/study/run/native/(?:Accent|Robot|WiFi)/2026112[4-8]/"
                     r"(?:official|control|guard)/(?:completion|intake|process)\.json", name)
            or re.fullmatch(r"r5/provenance/native_build/(?:(?:control|guard)/build_1/commands"
                            r"|unit_receipt)\.json", name)):
        return "host paths in recorded command and runtime metadata"
    return None


def public_name(original):
    parts = list(PurePosixPath(original).parts)
    if parts[0] == "r5":
        parts[0] = "guard_evaluation"
    parts[-1] = {"prepare_r5_inputs.py": "prepare_inputs.py",
                 "score_r5.py": "score_guard.py"}.get(parts[-1], parts[-1])
    return PurePosixPath(*parts).as_posix()


def fingerprint(path):
    data = path.read_bytes()
    return {"bytes": len(data), "sha256": sha256(data).hexdigest()}


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def verify_member_lineage(root):
    """Check exact members and documented derivatives before resolving frozen digests."""
    digest_list = root / MEMBER_DIGESTS
    require(fingerprint(digest_list)["sha256"] == MEMBER_DIGESTS_SHA256,
            "Frozen source member digest list changed")
    with digest_list.open(encoding="utf-8-sig", newline="") as file:
        source_rows = list(csv.DictReader(file))
    source = {r["file"]: {"bytes": int(r["bytes"]), "sha256": r["sha256"]} for r in source_rows}
    require(len(source) == len(source_rows) == 539, "Original source membership changed")
    release = json.loads((root / PUBLIC_DERIVATIONS).read_text(encoding="utf-8"))
    require(release["source_archive_sha256"] == ARCHIVE_SHA256, "Wrong frozen source archive")
    require(release["source_member_digests_sha256"] == MEMBER_DIGESTS_SHA256,
            "Wrong original source member digest list")
    changes = {r["file"]: r for r in release["edited_members"]}
    require(len(changes) == len(release["edited_members"]) and changes.keys() <= source.keys(),
            "An edited member repeats or has no source counterpart")
    require(changes.keys() == {name for name in source if derivation_reason(name) is not None},
            "Public derivations do not match the release's declared edit scope")
    seen = set()
    for name, original in source.items():
        relative = PurePosixPath(public_name(name))
        path = (root / relative).resolve()
        require(not relative.is_absolute() and path.is_relative_to(root.resolve()),
                f"Invalid original relative member {name!r}")
        public = fingerprint(path)
        if public != original:
            edit = changes.get(name)
            require(edit is not None and edit["source"] == original and edit["public"] == public
                    and edit["reason"] == derivation_reason(name), f"Unaccounted public derivative {name}")
            seen.add(name)
    require(seen == changes.keys(), "A listed derivative is byte-identical to its source")
    return {public_name(n): v for n, v in source.items()}, {"source_members": len(source), "byte_identical_members": len(source) - len(seen),
                    "documented_derivatives": len(seen)}


def match_frozen_digest(root, path, expected, verified_originals):
    """Use the frozen digest only after both source and public identities were checked."""
    key = path.relative_to(root.resolve()).as_posix()
    original = verified_originals.get(key)
    require(original is not None and original["sha256"] == expected,
            f"Frozen receipt disagrees with the original digest of {key}")
