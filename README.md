# WM_Latent_Dreamer4

<!-- registry:begin (Physical AI Model Taxonomy & Registry v1.3, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `prediction.world_dynamics` |
| Learning paradigm (method) | self_supervised |
| weights_origin | workshop (trained here) |
| evidence_level | smoke |
| S verdict | **pass**, seed repeats 4/4 pass (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 3).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | synthetic bouncing-ball videos |
| Verdict | **pass** - tokenizer and dynamics trained, loss decreased |
| Metric | dynamics loss, last 10 % / first 10 % = **0.8011** (reference: chance / trivial baseline = 1.0) |
| Training loss, first 10 % → last 10 % | 21.0199 → 16.83979 |
| Compute | 0.189 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 4/4 pass |

![training loss](results/curve.png)

## Notes

Dreamer 4 (Hafner et al. 2025) lucidrains/dreamer4 re-implementation (no public weights): video tokenizer + dynamics world model trained on synthetic bouncing balls with random discrete actions; 400 synthetic 8-frame 64 px videos; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/pubinfer.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/pubinfer.py --model dreamer4
python - <<'EOF'
import json; print(json.load(open("runs/pub_dreamer4/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
