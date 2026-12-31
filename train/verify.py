"""Verify the asset set, recipe digests, and optionally a new training trace."""

import argparse
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from .replay import ROOT, digest, replay


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_assets():
    asset = ROOT / "assets/s10_piper"
    listed = {}
    for row in (asset / "SHA256SUMS").read_text().splitlines():
        sha, name = row.split("  ", 1)
        listed[Path(name)] = sha
    xml = ET.parse(asset / "S10_Piper.xml")
    meshes = {Path("meshes", m.get("file")) for m in xml.findall("asset/mesh")}
    require(
        set(listed) == meshes | {Path("S10_Piper.xml"), Path("LICENSE.txt")},
        "Asset list mismatch",
    )
    for path, sha in listed.items():
        require(
            hashlib.sha256((asset / path).read_bytes()).hexdigest() == sha,
            f"Changed asset {path}",
        )
    print(f"Verified XML, license and {len(meshes)} meshes")


def verify_run(folder):
    policy = json.loads((folder / "initial.json").read_text())
    data = (folder / "trace.jsonl").read_text().splitlines()
    first, *actions, last = [json.loads(row) for row in data]
    require(
        first["kind"] == "start" and first["initial_sha256"] == digest(policy),
        "Initializer mismatch",
    )
    trials = {}
    survivors = []
    prev = None
    pending = False
    for row in actions:
        group, stage = key = row["group"], row["stage"]
        if key != prev:
            require(not pending, "Unfinished generation")
            trials, survivors = {}, []
            prev = key
        if row["kind"] == "try":
            require(row["id"] == len(trials), "Candidate order changed")
            trials[row["id"]] = row
            pending = True
            if row["loss"] is not None:
                survivors.append(row)
        elif row["kind"] == "retain":
            require(pending, "Missing trials")
            survivors = sorted(survivors, key=lambda r: r["loss"])[
                : 5 if stage is not None else 1
            ]
            require(
                survivors
                and [r["id"] for r in survivors] == row["ids"]
                and survivors[0]["loss"] == row["loss"],
                "Selection mismatch",
            )
            if stage is None:
                policy[group] = survivors[0]["params"]
            else:
                policy[group]["seq"][stage] = survivors[0]["params"]
            pending = False
        else:
            raise ValueError("Unknown event")
    require(not pending and prev is not None, "Incomplete trace")
    require(
        last["kind"] == "finish" and last["policy_sha256"] == digest(policy),
        "Final digest mismatch",
    )
    require(
        policy == json.loads((folder / "policy.json").read_text()),
        "Saved parameters disagree with trace",
    )
    print("Verified fresh training trace and saved policy")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    verify_assets()
    log = []
    policy = replay(log)
    require(
        digest(policy) == (ROOT / "trace/policy.sha256").read_text().strip(),
        "Policy digest mismatch",
    )
    print(
        f"Verified {sum(len(r.get('proposals', [])) for r in log)} proposals and final settings"
    )
    if args.run:
        verify_run(args.run)


if __name__ == "__main__":
    main()
