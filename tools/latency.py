"""Glass-to-glass video latency from a photodiode log or from hand-read video pairs. Method: docs/latency.md.

  uv run python -m tools.latency photodiode data/log.csv --photo-min-swing S [--window-ms 1000]
  uv run python -m tools.latency pairs data/pairs.csv --unit ms|frames [--fps 240]

photodiode: CSV with header t_us,led,photo. led = LED drive level (LED at the robot camera lens),
photo = photodiode level (photodiode on the headset lens). Each LED rising edge is matched to the
next unused photodiode rising edge within the window; flashes whose edge could belong to either of
two flashes are counted ambiguous, not paired (see latencies() for the one assumption left).
pairs: CSV with header source,headset, one event per row. A blank headset cell = the event never
showed up in the headset (dropped).
"""

import argparse
import csv
import math

import numpy as np

ON, OFF = 0.6, 0.4  # hysteresis thresholds as a fraction of the way from the signal's min to its max


def edges(t, x, min_swing=0.0):
    """Rising-edge times: the first sample at or above ON after the signal was last at or below OFF.

    A signal whose max - min is not above min_swing has no edges: the thresholds come from its own
    min and max, so without this a flat noisy signal (a dead video path) would turn noise into edges.
    """
    x = np.asarray(x, float)
    lo, hi = x.min(), x.max()
    if hi - lo <= min_swing:
        return []
    on, off = lo + ON * (hi - lo), lo + OFF * (hi - lo)
    out, high = [], bool(x[0] >= on)  # a signal that starts high has no edge at t[0]
    for ti, xi in zip(t, x):
        if not high and xi >= on:
            out.append(float(ti))
            high = True
        elif high and xi <= off:
            high = False
    return out


def latencies(led, photo, window):
    """Pair LED edges with photodiode edges (same units as window). Returns (latencies, unpaired, ambiguous).

    LED edge i's candidate is the first photodiode edge later than it and not already used. No
    candidate within window -> unpaired. Next LED edge before the candidate -> that edge could
    belong to either flash, so both flash i and flash i + 1 are ambiguous, not paired. Each
    photodiode edge pairs at most once.

    Assumption: each latency is shorter than the gap to the next flash. With every gap longer than
    the window this always holds (a longer latency is unpaired anyway); with closer flashes, a
    missed edge plus a latency longer than the gap can still give a wrong pairing.
    """
    lat, unpaired, ambiguous, j, shared = [], 0, 0, 0, False
    for i, a in enumerate(led):
        while j < len(photo) and photo[j] <= a:
            j += 1  # earlier edges either already paired or belong to nothing we sent
        if j == len(photo) or photo[j] - a > window:
            unpaired += 1
            shared = False
            continue
        clash = i + 1 < len(led) and led[i + 1] < photo[j]
        if shared or clash:  # shared: flash i - 1 clashed over this same candidate edge
            ambiguous += 1
        else:
            lat.append(photo[j] - a)
            j += 1
        shared = clash
    return lat, unpaired, ambiguous


def rows(path, header):
    """Yield (line number, cells) after checking the header; blank lines are skipped."""
    with open(path, newline="") as f:
        r = csv.reader(f)
        if [c.strip() for c in next(r, [])] != header:
            raise ValueError(f"line 1: header must be {','.join(header)}")
        for row in r:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"line {r.line_num}: expected {len(header)} columns, got {len(row)}")
            yield r.line_num, [c.strip() for c in row]


def number(cell, line):
    try:
        v = float(cell)
    except ValueError:
        v = math.nan
    if not math.isfinite(v):  # float() takes 'nan' and 'inf'; one nan makes min/max nan and hides every edge
        raise ValueError(f"line {line}: not a finite number: {cell!r}")
    return v


def read_photodiode(path):
    """Returns t (ms), led, photo as arrays. t_us must strictly increase (a wrapped micros() stops here)."""
    lines, data = [], []
    for n, cells in rows(path, ["t_us", "led", "photo"]):
        lines.append(n)
        data.append([number(c, n) for c in cells])
    data = np.array(data)
    if len(data) < 2:
        raise ValueError("need at least 2 samples")
    back = np.flatnonzero(np.diff(data[:, 0]) <= 0)
    if back.size:
        raise ValueError(f"line {lines[back[0] + 1]}: t_us does not increase (clock wrapped or sample repeated)")
    return data[:, 0] / 1000.0, data[:, 1], data[:, 2]


def read_pairs(path, unit, fps):
    """Returns (latencies in ms, dropped). Negative latency raises with the line number."""
    scale = 1000.0 / fps if unit == "frames" else 1.0
    lat, dropped = [], 0
    for n, (src, hs) in rows(path, ["source", "headset"]):
        s = number(src, n)
        if hs == "":
            dropped += 1
            continue
        d = number(hs, n) - s
        if d < 0:
            raise ValueError(f"line {n}: headset reading {hs} is before source reading {src}")
        lat.append(d * scale)
    return lat, dropped


def report(lat, counts, resolution):
    if lat:
        a = np.asarray(lat)
        print(f"n {a.size}  median {np.median(a):.1f} ms  p95 {np.percentile(a, 95):.1f} ms"
              f"  min {a.min():.1f}  max {a.max():.1f}")
    else:
        print("n 0  nothing paired")
    print("  ".join(f"{k} {v}" for k, v in counts.items()))
    print(f"resolution {resolution}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("photodiode")
    p.add_argument("log")
    p.add_argument("--window-ms", type=float, default=1000.0)
    p.add_argument("--photo-min-swing", type=float, required=True,
                   help="photodiode units; about half of (lit pulse - dark gap) read off the raw log."
                        " A smaller photodiode swing gives no edges, so every flash is unpaired.")
    q = sub.add_parser("pairs")
    q.add_argument("log")
    q.add_argument("--unit", choices=["ms", "frames"], required=True)
    q.add_argument("--fps", type=float, default=240.0)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "photodiode":
            t, led, photo = read_photodiode(args.log)
            photo_edges = edges(t, photo, args.photo_min_swing)
            lat, unpaired, ambiguous = latencies(edges(t, led), photo_edges, args.window_ms)
            report(lat, {"unpaired": unpaired, "ambiguous": ambiguous},
                   f"{np.median(np.diff(t)):.3f} ms (one sample period)")
        else:
            lat, dropped = read_pairs(args.log, args.unit, args.fps)
            report(lat, {"dropped": dropped},
                   f"{1000.0 / args.fps:.3f} ms (one frame = 1000/{args.fps:g} ms)")
    except ValueError as e:
        raise SystemExit(f"{args.log}: {e}")


if __name__ == "__main__":
    main()
