# Results: overview of documented core findings

> As of 2026-12-01. Numbers are as of the date of each series.

How measurements are made is described in [METHODIK.en.md](METHODIK.en.md). Every row gives the ID of its series in the
measurement log. † means the criterion was entered into the log afterwards (per its file it existed before the run).
‡ means the criterion was changed after preliminary values but before the main run. "INT8" here means training entirely in 8-bit integers (`SNAI_INT8_FULL=1`), not post-hoc quantisation.

## 1. INT8 learns as well as floating point

| Finding | Setup | Seeds | Verdict | Log ID |
|---|---|---|---|---|
| A cellular-world physics (frame t → frame t+1) is learned equally in INT8 (tied) and FP32 (untied); criterion: whole frame exact in ≥ 90 % of cases | width 32, 4 layers, two worlds (v1, v2) | 6 per cell (incl. prior series) | INT8 6/6 and FP32 6/6 in both worlds, two runs only just at the threshold; red probe 0.0 % | `snai-evo/wdh4` (+ `snai-evo/tief4`) |
| INT8 engine vs PyTorch FP32 with identical initial weights, data and order, on children's stories | width 96, 2 layers, ~0.37 M parameters | 3 pairs | **tie** (PyTorch 0.55 % worse; SnAI slightly ahead in 3/3 pairs; 25,000 steps) | `snai/geschichten-pytorch` † |
| Same comparison on the cellular world at width 128 | width 128, 2 layers | 3 per side | **level**, no rank separation (INT8 97.7 / 87.6 / 98.4; PyTorch 95.1 / 97.7 / 91.8 % whole frame correct; learned INT8 2/3, PyTorch 3/3); differences below ~5 points are not ruled out | `snai-evo/pytorch-gegenprobe128` ‡ |
| With this recipe (LR 1e-4, 24,000 windows) neither SnAI INT8 nor PyTorch FP32 learns copying, at any distance: the failure lies in the recipe, not in INT8 | 128/2/2, ctx 1024 | 3 × 2 arms | **no engine difference** (both 0/6) | `snai/kopier-torch-v4` |

## 2. What a tiny model can do

| Finding | Setup | Seeds | Verdict | Log ID |
|---|---|---|---|---|
| An INT8 model with ~0.37 M parameters writes German children's stories in sentence form without verbatim copies from training; coherence of content only in places | 96×2, 1,500-word vocabulary | 3 | 98–100 % pass the base filter (sentence count, characters, syllable pairs), 0 verbatim copies, held-out below trigram | `snai/geschichten-tiefe` †, `snai/geschichten-d96-probe` † (single run) |
| 4 instead of 2 layers barely help here (depth and parameter count change together) | 96×4 vs 96×2 | 3 | tie (−1.3 %) | `snai/geschichten-tiefe` † |

## 3. Stacking models instead of training them in one piece

| Finding | Setup | Seeds | Verdict | Log ID |
|---|---|---|---|---|
| Finished layers from different models can **not** be plugged together without further training | 512×4 | 6 pairs | failed | `snai/lego-stecken` |
| With a learned seam, combined model halves show no measurable loss against the whole model (threshold Q ≤ 1.07); a self-seam with the same extra data is 1–2 % better | 512×4, cut after layer 2 | 3 pairs | met (Q 1.000–1.007); trained foreign upper halves are 36–38 % better than untrained ones | `snai/multistack-naht-512` (+ `-gegenprobe`) |
| Stacking **early** (2 → 8 layers) recovers the full depth gain (small here, 5–6 %); stacking **late** with brief fine-tuning recovers nothing. Lower compute follows arithmetically but was not measured | width 64 | 3 | partial: early 3/3 "recovers", late 3/3 "does not" | `snai/multistack-stapel-64` |

## 4. Hardware

| Finding | Setup | Verdict | Log ID |
|---|---|---|---|
| A width-4096 model (2 layers) runs in training on an RTX 3050 (6 GB): max 5.0 GB on the card, 7.6 GB RAM; learning quality not measured by this | d4096, ctx 1024 | feasible | `snai/multistack-4096-machbar` |
| SnAI needs less RAM than PyTorch, but only because of the smaller fixed base; per parameter both need ~26 bytes (rough value from two sizes, as of October) | 96×2 and 512×4 | −77 % and −36 % | `snai/knirps-ram` † |

## Limits (as of each measurement)

- **Speed:** In the October comparison, SnAI was 4–6× slower per step than PyTorch (`snai/geschichten-pytorch`, tiny
  model on the CPU). Since then mainly the GPU path has been optimised: at width 2048, 2 layers, ctx 1024 on the
  RTX 3050, throughput rose from 194 to 1,594 characters/s within one day (about 8×), each stage bit-identical to the
  previous computation (`snai/multistack-durchsatz-ctx` → `snai/multistack-resident-bw`; the two end values were
  measured differently: mean over steps 20–150 vs median over 30 steps). The resident path has been adopted in the
  project since 12 Nov (`snai/gpu-port-hauptbaum`, effective from width 1024, without LoRA). A new speed comparison with
  PyTorch is pending; a new quality comparison (`snai/torchref-512`) gave no verdict, PyTorch was better in no seed.
- **Long runs:** In the old INT8 path a chess run (width 96) showed a form collapse after several 100,000 steps,
  depending on step count and repetition, not on the amount of material (`snai/schach-kollaps-trennung` †). The cause
  was the rounding ratchet in the 8-bit Adam; with stochastic rounding of both Adam moments the same run stayed intact
  over ~750,000 steps in all three seeds (`snai/merkmal-sr-lang` †, this recipe only). Long INT8 runs of other
  geometries are still only cited together with their own form measurement.
- **Depth:** On character-level text, more depth has not yet produced a text-loss gain above the 10 % threshold at any
  width tested (32–2048). Many
  stacking results can therefore only say "does no harm".
- **Size:** All learning findings come from models up to about 0.1 B parameters and one corpus per finding. What carries over to large models is open.
- **Separately trained blocks** (the true Lego principle) have not been measured yet.

## Historical documents

[INT8_FORK_ERGEBNISSE.md](INT8_FORK_ERGEBNISSE.md) describes a run from August 2026 that was still trained with a
since-fixed clipping bug. Read it as a historical record, not as a current result.
