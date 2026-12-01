# Methodology: How SnAI measures

> As of 2026-12-01.

SnAI is a hobby project running on home machines. That is exactly why every number has to be able to justify why it
can be trusted. This page describes how measurements are made; the results are in
[ERGEBNISSE_UEBERSICHT.en.md](ERGEBNISSE_UEBERSICHT.en.md).

## Why these rules exist

In October 2026, 14 early claims of the project were re-checked. 13 of them did not hold up. Typical causes: the success
measure was chosen after seeing the result, a measurement did not actually show what it was supposed to show, or a single
run was mistaken for a pattern. Since then, every measurement series follows the rules below.

## The core (always applies)

1. **Criterion first.** What "better", "learned" or "tie" means is written down before the first measured value is read.
   The criteria file is recorded with a checksum (md5); later versions get a new checksum and are logged as a change.
2. **Red probe.** Every measurement is tested once with a deliberately introduced fault (e.g. shuffled windows, swapped
   weights, wrong file). If it does not flag that fault, the measurement is invalid.
3. **Multiple seeds.** Usually three random starts per arm. A verdict only counts if all seeds agree; otherwise it is
   "seed-dependent".
4. **Under 10 % is a tie.** Smaller differences are not counted as wins. A tie is a full result.
5. **Finding and interpretation kept apart.** The number is the finding. An explanation stays a hypothesis until its own
   experiment confirms it, and is marked in the text as "interpretation, not measured".

## Further safeguards (depending on the series)

- **"Not learned" always comes with budget and recipe.** "Doesn't work" only means "not within N steps with this recipe".
- **Error channel before the verdict.** Training and measurement logs are checked for errors, NaN and warnings before any
  verdict is read.
- **Cross-check against a standard framework.** Central claims are checked against a PyTorch re-implementation (float32):
  same architecture, same initial weights, same data in the same order. The re-implementation is calibrated first (logits
  equal up to rounding) and gets a red probe. So far this is fully documented in the log for
  `snai-evo/pytorch-gegenprobe128`; for `snai/geschichten-pytorch` the calibration is documented but not the red probe of
  the re-implementation; for `snai/kopier-torch-v4` neither is in the log.
- **Bit-identity for code changes.** Engine optimisations must produce the same checksum as before for the same input, or
  they are not adopted.
- **Dry run.** Before a criterion is finalised, the evaluation runs without measurements over all planned checkpoints and
  reports where a verdict quantity is undefined.
- **Second opinions.** Criteria are read by independent reviewers (other AI models, a separate reviewer agent) before the
  start; objections are checked one by one against code and data and accepted or rejected with a reason.
- **State the limits openly.** Every series states its scope (width, depth, corpus, seeds, budget) and what explicitly
  remains open.

## The measurement log

Every series is kept in a measurement log (Messbuch) with a unique ID (e.g. `snai/geschichten-pytorch`): question,
time-stamped criterion, recipe (command, source checksums, machine, seeds), measured values, verdict, conclusion and
"open". The log itself records when a criterion was added afterwards or changed after the first values. This way every
claim in [ERGEBNISSE_UEBERSICHT.en.md](ERGEBNISSE_UEBERSICHT.en.md) can be traced back to its series.

## For other hobby projects: the smallest useful core

If you don't want the whole safety net, take these three points. They cost almost nothing:

1. Write down the success measure before you measure.
2. Break something on purpose once and check whether your measurement notices.
3. Run more than one random start.
