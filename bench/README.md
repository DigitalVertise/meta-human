# `bench/` — talking-avatar model evaluation harness

Picks the model that will drive the Talking Avatar experience ([DIG-12]), and keeps
picking one when things break. The design rule is that **the run never fails**: a
model that cannot be executed here is demoted to a weaker evidence tier, never
dropped, so the output is always a ranked fallback chain rather than a dead end.

[DIG-12]: https://linear.app/digital-vertise/issue/DIG-12/choose-model

## Quick start

```bash
pip install -r bench/requirements.txt   # optional: enables T1/T2 and TTS
python bench/make_inputs.py             # materialise the frozen test set
cd bench && python -m avatarbench run --start-tier T1_SPACE
```

Results land in `bench/results/`: `RESULTS.md` (ranked chains), `records.json`
(machine readable), `journal.jsonl` (every attempt), `artifacts/` (generated video).

Useful flags: `--offline` (skip every network tier), `--discover` (pull trending
Hub candidates into the run), `--deadline-s` (stop starting new work, still report),
`--start-tier` (highest tier to attempt).

## Evidence tiers

| Tier | How | Yields | Confidence |
| --- | --- | --- | --- |
| `T3_SELFHOST` | GPU box, model repo cloned | video + fps + VRAM + tunability | high |
| `T2_HOSTED` | Replicate / fal.ai | video + wall-clock + real cost | medium-high |
| `T1_SPACE` | free HF Space | video only | medium |
| `T0_CLAIMS` | model card | vendor-reported numbers, **unverified** | low |

T0 needs no compute and always succeeds, which is what guarantees every candidate
ends with a record. `RESULTS.md` labels anything below T2 as unverified.

## Loop-back

A failed attempt is classified (`failures.py`) and the class selects an ordered
list of config mutations. Each mutation is applied at most once per
(candidate, tier), so the ladder is finite:

| Failure | Ladder |
| --- | --- |
| CUDA OOM | 480p → fp16 → int8 → TeaCache → fewer frames → distilled |
| multi-GPU / NCCL | single GPU → single GPU + distill + int8 |
| flash-attn build | xformers → SDPA → eager |
| weights fetch | hf_transfer → anonymous → mirror → quantised re-upload |
| dependency conflict | pinned conda env → published Docker image |
| wrong input kind | swap still ↔ driving video |
| cold start | extend timeout to 15 min |
| transient 5xx/timeout | exponential backoff, config unchanged |
| incompatible | no retry, demote immediately |

Ladder exhausted → demote one tier. Bottom of the ladder → T0 record. Every
attempt is journalled as it completes, so an interrupted run resumes instead of
re-burning GPU minutes, and `--deadline-s` still produces a report.

## Layout

```
bench/
  candidates.json      frozen shortlist + exclusions (licence, claims, deploy refs)
  inputs/manifest.json frozen test set (media regenerated, not committed)
  make_inputs.py       materialises the test set, degrades to placeholders
  avatarbench/
    models.py          Tier / Candidate / Metrics / Attempt / Record
    failures.py        failure taxonomy + recovery ladders
    engine.py          the never-fail loop
    journal.py         append-only JSONL, resume
    metrics.py         ffprobe facts; optional SyncNet / ArcFace
    discovery.py       trending permissive Hub models
    report.py          scoring + RESULTS.md
    runners/           one per tier
  tests/
```

## Selection rules

- **Commercial licence required.** Only MIT / Apache-2.0 / BSD / CC0 can win a
  chain slot; others (e.g. HunyuanVideo-Avatar's community licence) are evaluated
  as a quality reference but excluded from the ranking.
- **Two chains, different weights.** Realtime is scored mostly on realtime factor,
  offline mostly on lip-sync and identity preservation.
- **Unmeasured ≠ zero.** A metric that could not be computed is recorded with the
  reason and excluded from the score, which is renormalised over what was measured.
  Weaker tiers then take a confidence multiplier so claims cannot outrank measurement.
- **Every chain ends in the existing 3D avatar**, which stays as the last-resort
  fallback in the app.

## Adding a candidate

Append to `candidates.json`. `space` / `hosted` / `selfhost` are each optional —
a missing one just means that tier reports "not configured" and the engine demotes.
Self-host entrypoints receive one `--config '<json>'` argument containing the
mutated config plus `portrait`, `audio`, `output`, `language`, and may print
`PEAK_VRAM_GB=<float>` to report VRAM.

## Notes

- No credentials live in this repo. `REPLICATE_API_TOKEN` / `FAL_KEY` are read from
  the environment; integration will run server-side, never from the browser.
- Quality metrics (SyncNet, ArcFace) are heavyweight optional extras. Without them
  the run still completes and the report says which numbers are missing and why.
