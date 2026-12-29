# Netflix Pipeline: Where the Waiting Hides

A tiny rebuild of the Netflix Technology Blog post "From Nine Hours to
One" (December 28, 2026), about rebuilding the platform that runs
machine learning over every delivered title to produce artwork
candidates, clips, tags, maturity-rating help, and summaries.

Netflix reported that a 45-60 minute episode took a median of about
nine hours on the old platform, and only 39% of that was compute. The
rest was waiting: jobs chained behind other jobs, video being moved,
and cached work being redone, none of it visible on dashboards that
tracked job duration. Their new platform, CPD Suite, cut median
turnaround about 9x with the same models; compute alone got about 4x
faster. Those are Netflix's reported numbers, not mine.

## What I built

A seeded simulation of the same shape of problem, small enough to run
anywhere. A season of episodes is requested several times with
overlapping subsets, plus a redelivery repeat. Each episode needs six
models, two of which are shared building blocks other pipelines depend
on. Durations are modelled on a simulated clock, not slept through,
and the parameters are set so the old design lands near the scale
Netflix reported. That calibration is deliberate and stated plainly:
this demonstrates the mechanism, it does not independently validate
Netflix's numbers.

Two designs run over the identical workload:

- **Old, chained jobs.** Every model is its own job in a dependency
  chain. Each job waits to be scheduled, then the video is moved to
  it. Shared building blocks are recomputed inside each pipeline that
  needs them. Repeated and overlapping requests redo finished work.
- **New, batched + cache + coalescing.** Models run together in a few
  batched steps. A run cache keyed on (flow, asset, code version) is
  checked in a cheap CPU step first, so a hit never requests a GPU.
  Shared blocks are computed once. Overlapping season requests are
  coalesced, so a covered request closes with the covering run instead
  of recomputing its episodes.

An ablation (batched steps only, no cache, no coalescing) separates
how much of the gain is faster compute from how much is avoided work.

## Measured results

20 seeds, medians reported. Reproduce with `python3 run_experiment.py`.

| Metric | Old design | Batched only | New design |
|---|---|---|---|
| Median turnaround | 551.1 min | 68.4 min | 54.7 min |
| Compute share of wall-clock | 40.1% | - | - |
| Episode computations | 1,200 | 1,200 | 320 |
| Cache hits | - | - | 400 |

- End-to-end speedup: **10.08x**
- Compute speedup: **4.97x**
- The gap between those two numbers is the point of the Netflix post:
  most of the win came from not waiting and not redoing work, not from
  faster models. Batching alone took turnaround from 551 to 68
  minutes; the cache and coalescing then cut episode computations
  from 1,200 to 320, because overlapping season requests mostly asked
  for episodes already computed.

## Honest limitations

- This is a simulation with modelled durations. No real video, GPUs,
  or Netflix infrastructure is involved.
- Parameters were calibrated so the old design sits near Netflix's
  reported scale (about nine hours, about 39% compute). The split
  emerging from the model is therefore illustrative, not a discovery.
- Real platforms also pay for failures, retries, stragglers, and
  cold starts, which this model omits. Netflix noted a later artwork
  pipeline rewrite brought their median to about 20 minutes; that
  step is not modelled here.

## Run it

```bash
python3 run_experiment.py   # writes results/summary.json
python3 -m pytest tests/    # 8 tests
```

Standard library only.

## Credit

Original: Netflix Technology Blog, "From Nine Hours to One"
(December 28, 2026). All Netflix figures above are as reported by
Netflix.

Built by Ashwitha Bathini.
Collaborator: Shajahan Mohammed — engineering review and validation.
