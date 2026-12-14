# Wildlife recognition with quantum-guided feature modulation

A local implementation and **small real-image pilot** of the standard-split protocol in wildlife-madhav.docx. The central question is whether a four-qubit simulated gate improves selective prediction over a parameter-matched classical gate at six passes.

Start with the [updated study and conclusions](STUDY.md), [plain-language explanation](EXPLAINED.md) and [extension reproduction guide](REPRODUCE.md). The [original pilot](OBSERVATIONS.md) and its [method](METHODS.md) remain available to distinguish the two training protocols.

The extension covers DINOv2-Small and Base, a detector-first pipeline, validation-fitted early stopping, one-pass prediction sets, a second wildlife sample, gate interventions and noise extrapolation. Browse the [comparison table](results/extension/comparison.csv), [paired comparisons](results/extension/paired.csv), and [per-image review decisions](results/extension/b_decisions.csv).

The [regional attention study](PATCH_STUDY.md) compares BioCLIP, DINOv3, and DINOv2 on the same splits with multi-scale attention and adaptive routing.

## Evidence

| File | Contents |
|---|---|
| [Manifest](manifest.json) and [splits](results/pilot/splits.csv) | Source frames, boxes, sequence IDs and fold assignments by zero-based manifest index |
| [Summary](results/pilot/summary.csv) and [paired comparisons](results/pilot/paired.csv) | Means, sample SD and paired Wilcoxon tests |
| [All scores](results/pilot/scores.csv) and [slice summary](results/pilot/slices.csv) | Shot and pass grids, classification, calibration, OOD, stress tests and first-seed ablations |
| [Predictions](results/pilot/predictions.csv) | Six-pass probabilities, entropy, mutual information and validation-based abstention |
| [Training](results/pilot/training.csv) and [resources](results/pilot/resources.csv) | Selected epochs, learned residual scales, training times, parameters and profiling |
| [Noise sweep](results/pilot/noise.csv) and [stress under noise](results/pilot/noisy_slices.csv) | First-seed density-matrix simulation and readout correction |
| [Secondary data](results/iwildcam/) | iWildCam 2022 eligibility counts before and after detection filtering |

## Reproduce the pilot

Use an isolated Python 3.10 environment without JAX. Run from the repository root. The first two Python scripts download the public frames listed in the fixed manifest and ImageNet ResNet-50 weights. Allow a few GB for the environment, features and checkpoints.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest -v test_pipeline
python fetch.py
python data.py
python train.py
python evaluate.py
python noise.py
python stress_noise.py
python resources.py
python report.py
python verify.py
```

The run used CPU PyTorch 2.11.0, torchvision 0.26.0, PennyLane 0.40.0 and the host's NumPy 2.2.6 with optional JAX disabled. The clean install pins NumPy 2.0.2 to satisfy PennyLane's declared constraint. Floating-point results and timings may vary. Training resumes by checkpoint filename. Use a separate clean checkout when changing the manifest or model settings to prevent stale cache reuse.

To regenerate the source selection, run `python select_data.py` before fetching. To unfreeze the encoder after warm-up on this sample, use `python train.py --full` and `python evaluate.py --full`. The latter saves separate CSVs in results/full. Plotting, noise analysis and profiling target the frozen pilot.

## Original secondary metadata audit

Run `python archive.py`, then `python secondary.py` and `python secondary.py --boxes`. HTTP range reads retrieve the ZIP index and two metadata files from [iWildCam 2022](https://lila.science/datasets/iwildcam-2022/). The audit selects the first qualifying nonempty frame by filename per sequence. It counts possible fold sizes for category and timestamp strata with at least one observation in every rounded fold. The optional detection filter uses the supplied MegaDetector v4 animal confidence ≥0.60. Counts include source taxonomy categories and do not represent validated animal-only species counts. The subsequent image experiment is documented in [the study](STUDY.md).

## Limits

These are pilot cohorts. Larger-scale training, unseen cameras, verified IR labels, hardware experiments and replication of end-to-end fine-tuning remain open. No speedup or quantum advantage is established.
