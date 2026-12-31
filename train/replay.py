"""Regenerate proposals and apply the recorded edit and selection events."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def events(folder, name):
    return [
        json.loads(line)
        for line in (folder / name).read_text(encoding="utf-8").splitlines()
    ]


def digest(obj):
    packed = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(packed.encode()).hexdigest()


def sweep(group, config):
    if group == "turn":
        return [
            dict(spread=s, narrow=n)
            for s, n in product(config["spread"], config["narrow"])
        ]
    rng = np.random.default_rng(config["seed"])
    return [
        {
            k: round(float(rng.uniform(*bounds)), 4)
            for k, bounds in config["bounds"].items()
        }
        for _ in range(config["count"])
    ]


def propose_stage(rng, parent, elite, cfg):
    batch = []
    for j in range(cfg["batch"]):
        base = (
            parent
            if not elite or j < cfg["from_seed"]
            else elite[rng.integers(len(elite))]
        )
        amplitude = 0 if j == 0 else rng.choice(cfg["amplitudes"]) * cfg["factor"]
        noise = rng.normal(size=(4, 6)) * cfg["sigma"] * amplitude
        batch.append(np.clip(base + noise, cfg["low"], cfg["high"]).round(4).tolist())
    return batch


def replay(folder, log=None):
    policy = read("configs/initial.json")
    policy["ascent"] = read("configs/ascent_seed.json")
    config = read("configs/search.json")
    selections = iter(events(folder, "selections.jsonl"))

    def consume(group, batch, **where):
        event = next(selections, None)
        expected = dict(group=group, candidates_sha256=digest(batch), **where)
        if not event or any(event.get(k) != v for k, v in expected.items()):
            raise ValueError(
                f"Unmatched selection or changed proposal batch in {group}, {where}"
            )
        if log is not None:
            log.append(dict(event, proposals=batch))
        return event

    for group in ("descent", "strafe", "turn"):
        batch = sweep(group, config[group])
        choice = consume(group, batch, kind="select", count=len(batch))["chosen"]
        if not 0 <= choice < len(batch):
            raise ValueError("Proposal index out of range")
        policy[group] = batch[choice]

    cfg = config["ascent"]
    rng = np.random.default_rng(cfg["seed"])
    for stage in cfg["stages"]:
        seq = policy["ascent"]["seq"]
        candidates, retained = {}, []
        for gen in range(cfg["generations"]):
            batch = propose_stage(rng, seq[stage], retained, cfg)
            event = consume("ascent", batch, kind="retain", stage=stage, generation=gen)
            candidates.update(enumerate(batch, gen * cfg["batch"]))
            indices = event["elite"]
            if len(indices) != cfg["keep"] or len(set(indices)) != len(indices):
                raise ValueError("Invalid retained list")
            candidates = {i: candidates[i] for i in indices}
            retained = list(candidates.values())
        seq[stage] = retained[0]
    if next(selections, None) is not None:
        raise ValueError("Unexpected trailing selection")

    for edit in events(folder, "edits.jsonl"):
        policy[edit["group"]].update(edit["set"])
        if log is not None:
            log.append(edit)
    return policy


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/replay"))
    parser.add_argument(
        "--trace-dir",
        type=Path,
        required=True,
        help="Extracted agent trace from Hugging Face",
    )
    opt = parser.parse_args()
    for name in ("selections.jsonl", "edits.jsonl", "policy.sha256"):
        if not (opt.trace_dir / name).is_file():
            parser.error(f"Missing {name} in {opt.trace_dir}")
    log = []
    policy = replay(opt.trace_dir, log)
    expected = (opt.trace_dir / "policy.sha256").read_text().strip()
    if digest(policy) != expected or policy != read("configs/policy.json"):
        raise ValueError(
            "Policy hash differs from recorded selection. Use train.search for new edits."
        )
    opt.out.mkdir(parents=True, exist_ok=True)
    save(opt.out / "policy.json", policy)
    with (opt.out / "proposals.jsonl").open("w") as f:
        for row in log:
            print(json.dumps(row), file=f)
    print(
        f"{sum(len(row.get('proposals', [])) for row in log)} proposals. Policy SHA256 {expected}"
    )


if __name__ == "__main__":
    main()
