# Lane notes: latency-study

Tooling and a written method to measure glass-to-glass video latency, and a minimal kit for a VR vs
Web Teleop pilot. No hardware and no people in this lane: every number below comes from synthetic
data and none of it is a result.

## Files

- `tools/latency.py`: `photodiode` (LED/photodiode CSV log) and `pairs` (readings off a 240 fps
  phone video) subcommands. Prints n, median, p95, min, max in ms, unpaired / ambiguous / dropped
  counts and the resolution.
- `tools/pilot.py`: `schedule` (two-condition AB/BA order, seeded), `sus`, `tlx` scoring.
- `docs/latency.md`: method, parts, placement, resolution, empty baseline log.
- `docs/pilot-protocol.md`: within-subjects protocol draft, analysis plan, stop rules, IRB outline.
- `tests/test_latency.py` (20 tests), `tests/test_pilot.py` (11 tests).

## Decisions

- Matching pairs only what it can attribute. Each photodiode edge pairs at most once. If the next
  LED edge comes before an LED edge's candidate, that edge could belong to either flash, so both
  flashes are `ambiguous` and skipped; nothing within the window is `unpaired`. Nearest-edge
  matching would turn one missed flash into a run of wrong latencies. One assumption is left: each
  latency is shorter than the gap to the next flash. Flash gaps longer than the window make it
  always true, which is why the method asks for them.
- Edges use hysteresis at 40 % / 60 % of the way from the signal's min to its max, so noise on a
  step gives one edge. Because those thresholds follow the signal, a photodiode that sees only
  noise (dead video path) would still give edges and read as a short latency, so `photodiode`
  requires `--photo-min-swing`: a photodiode swing at or below it gives no edges and every flash
  is `unpaired`. It is required, not defaulted, because its units are the logger's raw ADC counts. The headset's pulsed display gives a pulse train; the first pulse after an
  LED edge is the one that counts, the rest are skipped by the matcher.
- Every cell must be a finite number (`float()` alone takes `nan` and `inf`; one `nan` photodiode
  sample made min/max `nan`, so no edges and every flash read `unpaired`). In `photodiode`, `t_us`
  must strictly increase, so a wrapped 32-bit `micros()` or a repeated sample stops with the line
  number instead of reading as a run of unpaired flashes.
- In `pairs`, a blank headset cell counts as `dropped` (the event never showed in the headset), and a
  negative difference stops with the line number.
- The timer variant (B1) writes the value seen in the headset as `source` and the live value as
  `headset`, so both variants share one formula: headset minus source.
- `schedule` supports exactly two conditions. A third needs a Williams design, which is later work.

## Deferred on purpose

- The microcontroller sketch that produces the photodiode CSV.
- A third study condition (gamepad) and the Williams design.
- Any analysis script for the pilot; add it when there is data.

## What changed

Two new tools (`tools/latency.py`, `tools/pilot.py`) with tests, and three docs. No existing file
was edited; no dependency was added (numpy plus stdlib `csv`, `random`, `argparse`).

## Why

No improvement to the video path can be claimed until a baseline exists, and a baseline needs a
method whose numbers can be defended. The pilot kit fixes the counterbalancing and scoring before
any participant is seen, so they cannot be tuned after the fact.

## How to verify

```
uv sync --locked
uv run pytest -q
uv run python -m tools.latency photodiode data/<synthetic log>.csv --photo-min-swing 350
uv run python -m tools.latency pairs data/<pairs>.csv --unit frames --fps 240
uv run python -m tools.pilot schedule --participants 12 --conditions vr web --seed 0
uv run python -m tools.pilot schedule --participants 12 --conditions vr web pad   # rejected
```

## What was measured in this run (synthetic checks only)

Synthetic files were generated into `data/` (git-ignored) by a throwaway script, not committed: 1 kHz logs, LED on
for 100 ms, photodiode 120 low / 850 high plus Gaussian noise (sigma 25), synthesised delay 87.3 ms.

| check | output |
|---|---|
| `uv run pytest -q` | 58 passed (27 before this lane) |
| photodiode, 30 flashes at random 1.2-1.8 s gaps, window 1000 ms, `--photo-min-swing 350` (all photodiode rows) | n 30, median 87.0 ms (synthesised 87.3, sample period 1.000 ms), unpaired 0, ambiguous 0 |
| photodiode, 30 flashes 400 ms apart, no edge removed | n 30, median 88.0 ms, unpaired 0, ambiguous 0 |
| same, photodiode edge of flash 11 removed, window 1000 ms | n 28, median 88.0 ms (unchanged), unpaired 0, ambiguous 2 (flash 11 and flash 12 share one edge) |
| same file, `--window-ms 300` (window shorter than the spacing) | n 29, median 88.0 ms, unpaired 1, ambiguous 0 |
| same LED column, photodiode replaced by 120 plus noise (sigma 25), a dead video path | n 0, unpaired 30, ambiguous 0 |
| same dead-path file, `--photo-min-swing 0` (guard off) | n 30, median 5.5 ms, min 1.0, max 20.0: noise read as latency, which is what the guard is for |
| 8 flashes 1500 ms apart, 80 ms delay, `t_us` wrapping past 2^32 between flash 3's LED and photodiode edges | before the fix: n 2, median 80.0 ms, unpaired 6, exit 0. After: exit 1, "line 3242: t_us does not increase (clock wrapped or sample repeated)" |
| 3 flashes, one photodiode cell `nan` | exit 1, "line 52: not a finite number: 'nan'" |
| pairs, headset cell `nan` | exit 1, "line 3: not a finite number: 'nan'" |
| `photodiode` without `--photo-min-swing` | exit 2, "the following arguments are required: --photo-min-swing" |
| pairs, 20 rows, `--unit ms`, synthesised 87 ms | n 20, median 87.0 ms, dropped 0, resolution 4.167 ms |
| pairs, 20 rows, `--unit frames --fps 240`, synthesised 21 frames | n 20, median 87.5 ms (21 x 1000/240), dropped 0, resolution 4.167 ms (one frame = 1000/240 ms) |
| `pilot schedule --participants 12 --conditions vr web --seed 0` | 12 rows, 6 vr-web and 6 web-vr |
| `pilot schedule ... --conditions vr web pad` | exit 1, "needs exactly two different conditions; three conditions (Williams design) are later work" |
| `pilot sus` on 3 rows | 75.0, 50.0, 100.0 (hand-computed: 75, 50, 100) |
| `pilot tlx` on 2 rows | 35.0, 0.0 (hand-computed: mean of 10..60 = 35, all zeros = 0) |

The 87.0 vs 88.0 medians differ because the flash times differ: an edge lands on the first 1 ms
sample at or after it, so a 87.3 ms delay reads as 87 or 88 depending on where the flash falls
between samples.

Not measured: anything on the Quest 3, the robot, its cameras, or with participants.

## Questions an interviewer could ask

1. Why does the matcher mark a flash `ambiguous` instead of pairing it with the nearest photodiode
   edge? What would nearest-edge matching report after one missed flash when flashes are closer
   together than the window?
2. The robot camera runs at 30 fps and the headset display refreshes in pulses. How much of the
   spread in your latency samples is where a flash lands in those periods rather than pipeline
   delay, and how would you tell them apart?
3. With 12 participants in an AB/BA design, what does a carryover effect do to the paired
   comparison, and how would you detect it in your data?
