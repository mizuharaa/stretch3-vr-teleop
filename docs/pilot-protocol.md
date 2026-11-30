# Pilot study protocol: VR teleop vs Web Teleop

Status: draft. Not reviewed by an IRB, not signed off by an advisor, not run. No results exist.
Blank cells (`___`) are decisions to make and write down before the first session.

## Question

For nursing students driving a Stretch 3 through three bedside tasks, how do task time, success,
workload (Raw NASA-TLX) and usability (SUS) differ between this repo's Quest 3 teleop and Hello
Robot's Web Teleop? A pilot of 12 is for feasibility and effect-size estimates, not for a
significance claim.

## Design

- Within-subjects: every participant uses both conditions.
- n = 12 nursing students.
- Conditions: **VR** (Quest 3, `teleop.run --input quest --robot real`) and **Web** (Web Teleop in a
  browser on a laptop).
- Counterbalancing: half do VR first, half Web first. The order per participant comes from the
  tool; record the seed used.

  ```
  uv run python -m tools.pilot schedule --participants 12 --conditions vr web --seed ___
  ```

- Task order is the same in both conditions (fetch, deliver, floor).
- Later work, not in this pilot: a gamepad condition. A third condition would need a different
  counterbalancing scheme (Williams design), which the tool refuses for now.

## Tasks

In a mock patient room, the same layout for every session:

1. **Fetch a supply**: pick a supply item from a cart or shelf.
2. **Deliver to the bedside**: place it on the bedside table.
3. **Pick up from the floor**: pick an item up off the floor.

Success rule per task, fixed before the first session: ___. Time limit per task: ___ s.
Practice time per condition before its tasks: ___ min.

## Measures

| measure | when | how |
|---|---|---|
| task time | each task | seconds from the start cue to success, or the limit |
| success | each task | yes / no by the rule above |
| Raw NASA-TLX | after each condition | six subscales 0-100 (mental, physical, temporal, performance, effort, frustration); performance runs from 0 = perfect to 100 = failure; score = unweighted mean |
| SUS | after each condition | ten items, 1-5; standard scoring to 0-100 |

Scoring (participant ids only in these files):

```
uv run python -m tools.pilot sus data/pilot/sus.csv   # participant,condition,q1..q10
uv run python -m tools.pilot tlx data/pilot/tlx.csv   # participant,condition,mental,physical,temporal,performance,effort,frustration
```

## Session script

1. Welcome, consent form, a short demographics form without name (year of study, prior VR use,
   prior robot use).
2. Safety briefing: where to stand, how to ask to stop, what the operator's stop button does.
3. First condition from the schedule: practice, then the three tasks, timed.
4. Raw NASA-TLX, then SUS, for that condition.
5. Short break; check for VR discomfort.
6. Second condition: practice, three tasks, TLX, SUS.
7. Open question: which did you prefer and why. Debrief.

The operator holds the robot's stop button for the whole session and resets the room between tasks.

## Analysis plan

Per participant and condition: total task time, number of tasks succeeded, Raw TLX, SUS. For each
measure, take the per-participant difference (VR minus Web):

- Paired t-test on the differences if they look roughly symmetric without outliers (plot them; a
  normality test has little power at n = 12), otherwise Wilcoxon signed-rank.
- Report the difference (mean for the t-test, median for Wilcoxon) with a confidence interval, not
  only a p value.
- Check for an order effect: compare the differences of the VR-first and Web-first groups.
- Success counts are reported per condition and task; no test at this n.

No analysis script yet: add it when there is data (`scipy.stats.ttest_rel` and `wilcoxon` are
already in the project venv).

## Exclusion and stop rules

Decided before the first session:

- A participant who does not complete both conditions is left out of the paired analysis and
  reported as a dropout with the reason.
- A technical failure (robot fault, video or headset link down) ends that attempt; record it. The
  condition is re-run once if time allows, otherwise the participant is a dropout.
- Stop at once, no reason needed, when the participant asks. Stop when the participant reports
  nausea, dizziness or eye strain in the headset.
- The operator stops the robot when it moves toward a person, does something unexpected, or a
  safety behaviour from the README misbehaves. Any contact between the robot and a person ends the
  session and the study pauses until the cause is understood.

## Data handling

- Participants get ids (P01, P02, ...) from the schedule. Names appear only on consent forms, which
  are stored apart from the data and never scanned into the dataset.
- Response files, timing sheets and any video stay out of this repo (`data/` is git-ignored) and on
  the storage the IRB approves. Video, if any, only with consent and aimed at the robot and screen,
  not at faces.
- The repo gets only aggregate results, and only after approval allows it.

## IRB outline

- Ask for exempt review under 45 CFR 46.104(d)(3) (benign behavioural intervention with adults,
  data from surveys and observation). A moving robot near participants may make the IRB route it
  as expedited instead; the IRB decides.
- A faculty advisor signs off and is listed as PI; human-subjects training done before recruiting.
- The application needs: this protocol, consent form, recruitment text (participation voluntary and
  unconnected to grades), the risk description (robot motion, VR discomfort) with the stop rules
  above as mitigations, the data handling plan, and copies of SUS and NASA-TLX.
