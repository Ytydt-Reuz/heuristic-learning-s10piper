"""Fit code-policy parameters by running the public MuJoCo lessons."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np

from .replay import digest, events, propose_stage, read, save, sweep
from .rollout import loss, run

FIT = read("configs/fit.json")
SEARCH = read("configs/search.json")


def initial():
    policy = read("configs/initial.json")
    policy["ascent"] = read("configs/ascent_seed.json")
    for group in ("turn", "strafe", "descent"):
        policy[group] = sweep(group, SEARCH[group])[0]
    return policy


def candidates(group, policy):
    spec = FIT[group]
    base = policy[group]
    if group in ("strafe", "turn", "descent"):
        return sweep(group, SEARCH[group])
    if group == "flat":
        return [dict(base, speed=s) for s in spec["speeds"]]
    if group == "arm":
        versions = [base.copy()]
        for e in events("edits.jsonl"):
            versions.append({**versions[-1], **e["set"]})
        return [dict(v, speed=s) for s in spec["speeds"] for v in versions]
    if group in ("ramp_up", "ramp_down"):
        return [
            dict(base, gravity=base["gravity"] * g, offset=base["offset"] + d)
            for g, d in product(spec["gravity_scale"], spec["offset_delta"])
        ]
    raise ValueError(group)


def feedback(job):
    policy, lessons = job
    try:
        rows = [run(policy, lesson) for lesson in lessons]
        value = float(np.mean([loss(r) for r in rows]))
        if np.isfinite(value):
            return {"loss": value, "feedback": rows}
        raise FloatingPointError("Nonfinite loss")
    except (FloatingPointError, ValueError) as exc:
        return {"loss": None, "error": str(exc)}


def fit(policy, group, budget, workers, write):
    lessons = FIT[group]["lessons"]
    climbing = group == "ascent"
    cfg = SEARCH["ascent"]
    rng = np.random.default_rng(cfg["seed"])
    stages = cfg["stages"] if climbing else [None]
    for stage in stages:
        elite = []
        count = 0
        for gen in range(cfg["generations"] if climbing else 1):
            if climbing:
                batch = propose_stage(
                    rng, policy[group]["seq"][stage], [r["params"] for r in elite], cfg
                )
            else:
                batch = candidates(group, policy)
            if budget is not None:
                batch = batch[:budget]
            jobs = []
            for v in batch:
                child = deepcopy(policy)
                if climbing:
                    child[group]["seq"][stage] = v
                else:
                    child[group] = v
                jobs.append((child, lessons))
            for v, stats in zip(batch, workers.map(feedback, jobs), strict=True):
                event = {
                    "kind": "try",
                    "group": group,
                    "stage": stage,
                    "generation": gen,
                    "id": count,
                    "params": v,
                    **stats,
                }
                write(event)
                count += 1
                if stats["loss"] is not None:
                    elite.append(event)
            if not elite:
                raise RuntimeError(
                    f"No finite training loss for {group}. See the trace."
                )
            elite = sorted(elite, key=lambda row: row["loss"])[
                : cfg["keep"] if climbing else 1
            ]
            best = elite[0]
            write(
                {
                    "kind": "retain",
                    "group": group,
                    "stage": stage,
                    "generation": gen,
                    "ids": [row["id"] for row in elite],
                    "loss": best["loss"],
                }
            )
            print(group, stage, gen, "retained", best["id"], flush=True)
        if climbing:
            policy[group]["seq"][stage] = best["params"]
        else:
            policy[group] = best["params"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=[*FIT, "all"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--limit", type=int, help="Cap candidates per sweep or per ascent generation"
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--start", type=Path, help="Warm start from a policy JSON")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Positive worker and candidate counts required.")
    policy = json.loads(args.start.read_text()) if args.start else initial()
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out / "initial.json", policy)
    with (
        (args.out / "trace.jsonl").open("w") as f,
        ProcessPoolExecutor(args.workers) as workers,
    ):

        def write(row):
            print(json.dumps(row, allow_nan=False), file=f, flush=True)

        write(
            {
                "kind": "start",
                "group": args.group,
                "limit": args.limit,
                "initial_sha256": digest(policy),
            }
        )
        for group in FIT if args.group == "all" else [args.group]:
            fit(policy, group, args.limit, workers, write)
            save(args.out / "policy.json", policy)
        write({"kind": "finish", "policy_sha256": digest(policy)})


if __name__ == "__main__":
    main()
