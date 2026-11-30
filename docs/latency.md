# Glass-to-glass video latency

Status: method and tooling only. Nothing on this page is a measurement. The log table at the end is
empty until the real headset and robot are on the bench.

## What is measured

Glass-to-glass latency here means: the time from light entering the robot camera lens (D405 on the
wrist, or D435i on the head) to the same light leaving the Quest 3 lens. It covers camera exposure
and readout, USB, encoding, the Wi-Fi hop, decoding, the headset compositor and the display.

What it leaves out:

- The control leg. Quest controller to joint motion is a separate number: `teleop.bench` measures
  only send-to-motion on the backend, and the Quest-to-laptop hop is not measured anywhere yet.
- Head-motion-to-photon. The Quest reprojects its own head tracking locally, so turning your head is
  not delayed by the video stream. This method does not measure that.
- The other camera. Each camera is its own pipeline and gets its own row in the log.

This repo does not stream camera video to the headset yet. The method applies to whichever video
path gets built, and the same method measures Web Teleop on a laptop screen (put the photodiode,
or the phone, on the screen instead of the headset lens). Name the path in every log row.

Rule: measure a baseline before claiming any improvement. A change only counts against a baseline
row with the same camera, video path and method.

## Method A: LED and photodiode

One microcontroller drives an LED in front of the robot camera and reads a photodiode on the headset
lens, so both edges are timestamped by one clock and no clock sync is needed.

Parts: a microcontroller with a digital output and an analog input; one LED with its resistor; one
photodiode or phototransistor with its resistor; a USB cable to the laptop; tape and something to
block ambient light (a dark room or a cardboard shroud over the headset lens).

Placement:

1. LED a few centimetres in front of the robot camera lens, so it fills a bright patch of the image.
2. Headset on a stand (not on a head). Find the lens area where that bright patch appears and tape
   the photodiode over it, facing into the lens.
3. Darken the scene, so the gap between flashes reads dark at the photodiode.

Flashing:

- At least 100 flashes per row. A p95 from fewer than about 100 events is close to the maximum.
- LED on for about 100 ms each time, longer than one camera frame, so every flash is captured.
- Random gaps between flashes, so they do not lock to the camera frame rate or display refresh.
- Every gap longer than `--window-ms` (default 1000 ms), and the window longer than the worst
  latency you expect. If two flashes fall inside one window and a flash is missed, the tool cannot
  tell which flash the next photodiode edge belongs to; it counts both flashes as `ambiguous`
  instead of pairing either. With gaps longer than the window, nothing is ambiguous and every
  pairing is forced. With closer flashes, each pairing assumes the latency is shorter than the gap
  to the next flash, which is why the gaps must be longer than the window.

The log is a CSV that any logger must produce (the microcontroller sketch is later work). Made-up
values, format only:

```
t_us,led,photo
0,0,112
1000,0,118
...
```

`t_us` is the microcontroller's microsecond clock, `led` the LED drive level, `photo` the raw
photodiode reading. Sample at 1 kHz or faster.

The headset display lights each frame only briefly, so the photodiode sees a pulse train, not a
clean step. The tool takes the first pulse after each LED edge and skips the rest. Before trusting a
run, plot a few seconds of the raw log and check that each lit frame shows up as a pulse and the
dark gaps sit well below the pulses. A sample rate too slow for the pulses, or a bright background,
breaks the edge detection.

Read the dark-gap level and the lit-pulse level off that plot and pass about half their difference
as `--photo-min-swing` (raw photodiode units). The edge thresholds come from the signal's own min
and max, so a photodiode that sees only noise (a dead video path) would otherwise produce edges and
read as a short latency. With the knob, a photodiode swing at or below it gives no edges, and every
flash is reported `unpaired`.

## Method B: 240 fps phone video

No electronics. A phone films the source and the headset view in the same shot, and you read the
video one frame at a time. Use the phone's slow-motion mode and check its real capture rate (some
phones save slow motion at a 30 fps playback rate): `ffprobe -v error -select_streams v:0
-show_entries stream=r_frame_rate,nb_frames video.mp4`, or film a stopwatch. Pass the capture rate
as `--fps`, never the playback rate. Step frame by frame in a player that can (VLC, the `e` key).

B1, timer (`--unit ms`): a millisecond timer on a screen in front of the robot camera; the phone
films that screen and the headset lens side by side. In one video frame, the headset shows the timer
as it was when the light entered the robot camera, and the screen shows it now. Write the value seen
in the headset as `source` and the value on the screen as `headset` (the time the light left the
lens). Read at least 30 frames spread across the video.

B2, LED (`--unit frames`): an LED in view of both the phone and the robot camera. For each flash,
write the phone frame number where the LED turns on directly as `source`, and the frame number where
it turns on in the headset view as `headset`. At least 30 flashes, spaced a second or more apart.
Format (made-up values):

```
source,headset
1013,1100
2013,
```

A blank `headset` cell means the event never showed (or was unreadable) in the headset; it is
counted as `dropped`, not paired. A headset reading before its source reading is an error and the
tool stops with the line number.

## Running the tools

```
uv run python -m tools.latency photodiode data/log.csv --photo-min-swing S --window-ms 1000
uv run python -m tools.latency pairs data/pairs.csv --unit ms --fps 240
uv run python -m tools.latency pairs data/pairs.csv --unit frames --fps 240
```

Each prints `n`, median, p95, min and max in ms, the unpaired / ambiguous (photodiode) or dropped
(pairs) counts, and the resolution. Logs stay under `data/` (git-ignored).

## Resolution

- Photodiode: each edge time is quantised to one sample period (1 ms at 1 kHz), so one latency can
  be off by up to one sample. The spread between events is not error: it is real jitter from where a
  flash lands in the camera's frame period and the display's refresh period.
- LED frames: each reading is quantised to one phone frame, 1000/240 = 4.17 ms at 240 fps, so a
  difference can be off by up to one frame each way.
- Timer: one phone frame, and also no finer than the timer screen's refresh period (16.7 ms on a
  60 Hz monitor). A faster monitor helps. Digits caught mid-update are unreadable: leave the cell
  blank.

## Someone else's number

Another group reported 94.5 ms glass-to-glass for their setup: a Quest 3 showing a ZED Mini stereo
camera sent from a Jetson Orin. That is their number for their hardware and sender, not for the
Stretch D405 / D435i over this repo's path, and not something measured here. (Citation to be added
before this is quoted.)

## Log

Baseline first; each later row changes one thing and names it.

| date | change from baseline | camera | video path | method | n | median ms | p95 ms | min ms | max ms | unpaired / ambiguous / dropped | resolution ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| | baseline | | | | | | | | | | |
| | | | | | | | | | | | |
