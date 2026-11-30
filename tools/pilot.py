"""Pilot-study kit: counterbalanced condition order, SUS and Raw NASA-TLX scoring. Protocol: docs/pilot-protocol.md.

  uv run python -m tools.pilot schedule --participants 12 [--conditions vr web] [--seed 0]
  uv run python -m tools.pilot sus responses.csv    # participant,condition,q1..q10 (each 1..5)
  uv run python -m tools.pilot tlx responses.csv    # participant,condition + the six TLX subscales (each 0..100)

Scores print as CSV: participant,condition,score. Response files hold participant ids only, never names.
"""

import argparse
import csv
import random

SUS = [f"q{i}" for i in range(1, 11)]
TLX = ["mental", "physical", "temporal", "performance", "effort", "frustration"]


def schedule(participants, conditions, seed):
    """[(id, order)] for two conditions: both orders equally often (the first order gets the odd one
    out), seeded shuffle of who gets which."""
    if len(conditions) != 2 or conditions[0] == conditions[1]:
        raise ValueError("needs exactly two different conditions; three conditions (Williams design) are later work")
    both = [tuple(conditions), tuple(reversed(conditions))]
    assigned = [both[i % 2] for i in range(participants)]
    random.Random(seed).shuffle(assigned)
    return [(f"P{i:02d}", order) for i, order in enumerate(assigned, 1)]


def sus(items):
    """System Usability Scale, 0..100: odd items score-1, even items 5-score, sum x 2.5. Items 1..5."""
    if len(items) != 10 or any(x not in (1, 2, 3, 4, 5) for x in items):
        raise ValueError(f"SUS needs 10 items, each 1..5, got {items}")
    return 2.5 * sum(x - 1 if i % 2 == 0 else 5 - x for i, x in enumerate(items))


def raw_tlx(sub):
    """Raw (unweighted) NASA-TLX, 0..100: mean of the six subscales, each 0..100."""
    if len(sub) != 6 or any(not 0 <= x <= 100 for x in sub):
        raise ValueError(f"Raw TLX needs 6 subscales, each 0..100, got {sub}")
    return sum(sub) / 6


def score_file(path, kind):
    """[(participant, condition, score)] for a response CSV; a bad row raises with its line number."""
    cols, fn = (SUS, sus) if kind == "sus" else (TLX, raw_tlx)
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        missing = [c for c in ["participant", "condition", *cols] if c not in (r.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        out = []
        for row in r:
            try:
                out.append((row["participant"], row["condition"], fn([float(row[c]) for c in cols])))
            except (ValueError, TypeError) as e:
                raise ValueError(f"{path} line {r.line_num}: {e}") from None
        return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("schedule")
    s.add_argument("--participants", type=int, required=True)
    s.add_argument("--conditions", nargs="+", default=["vr", "web"])
    s.add_argument("--seed", type=int, default=0)
    for kind in ("sus", "tlx"):
        sub.add_parser(kind).add_argument("csv")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "schedule":
            rows = schedule(args.participants, args.conditions, args.seed)
            print("participant,first,second")
            for pid, order in rows:
                print(f"{pid},{order[0]},{order[1]}")
        else:
            rows = score_file(args.csv, args.cmd)
            print("participant,condition,score")
            for pid, cond, score in rows:
                print(f"{pid},{cond},{score:.1f}")
    except ValueError as e:
        raise SystemExit(f"error: {e}")


if __name__ == "__main__":
    main()
