# A small accuracy gain leaves the calibration question open

Across five paired splits of 240 Snapshot Serengeti crops, the simulated four-qubit model classified **175 of 180 test appearances** correctly. The parameter-matched classical gate classified 173 correctly. Only 136 unique images appeared in test sets. Each split contained 36 examples, so a single error changes its accuracy by 2.78 percentage points.

The quantum model's mean calibration error, Brier score and selective risk were slightly lower than the classical gate's. The paired tests gave **p = 0.625, 0.8125 and 1.0**, respectively. This pilot cannot establish a reliable benefit. The simpler plain head achieved almost the same selective risk at lower measured latency.

## Six passes with exact circuit expectations

| Model | Accuracy, mean ± SD | Macro-F1 | ECE ↓ | Brier ↓ | AURC ↓ | Empty AUROC ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Plain MC dropout | 96.1 ± 3.2% | .955 | .1419 | .1007 | .00429 | .891 |
| Classical gate | 96.1 ± 3.2% | .953 | .1305 | .0988 | .00477 | .889 |
| MPS | 96.7 ± 3.6% | .959 | .1248 | .0965 | .00474 | .891 |
| Ensemble | 96.1 ± 3.2% | .952 | .1254 | .0982 | .00465 | .888 |
| Quantum gate | 97.2 ± 2.0% | .967 | .1258 | .0954 | .00430 | .891 |

The validation threshold targeted 90% retention. Both quantum and classical gates retained 83.9% on average and achieved 99.3% mean accuracy among retained images. The difference between target and realized coverage matters for staffing a review queue. The 20 empty triggers are full scenes while positives are cropped animals, so the OOD result may partly reflect framing.

![Reliability bins and risk by retained fraction](results/pilot/calibration.png)

The left panel pools test appearances. Small low-confidence bins produce unstable accuracy estimates. The right panel averages the per-split risk at each retained count.

## Occlusion and blur mattered more than shot count

The quantum model scored 96.7% on daytime frames and 97.8% on nighttime frames. Nighttime accuracy tied the classical gate. Both reached 93.3% for reedbuck, the smallest class. There were only six reedbuck examples in each test set.

With the larger mask, quantum accuracy fell to 79.4% and classical accuracy to 80.0%. With the wider blur kernel the scores were 81.1% and 78.9%. These results do not show consistent protection against degraded images.

![Slice accuracy, macro-F1 and inference cost](results/pilot/slices.png)

At six passes, quantum accuracy was 97.2%, 95.6%, 96.7% and 97.2% for 64, 256, 1024 and exact shots. The fluctuations show no monotonic trend. Shot sampling shares the random stream with dropout, so a change in sampling can also change the masks.

![Accuracy, calibration and timing by pass and shot budget](results/pilot/shots.png)

## Noise and cost

For seed 41, increasing simulated noise from zero to four times the reference setting shifted Z expectations by 0.528 on average in absolute value. Accuracy stayed at 34/36. ECE increased from 0.0892 to 0.0949, with readout correction reducing it to 0.0947. The [noise sweep](results/pilot/noise.csv) gives no accuracy breakpoint. A separate [paired stress comparison](results/pilot/noisy_slices.csv) uses identical dropout masks across ideal, noisy and corrected evaluations.

Both gates added 1,596,624 parameters. The median time for one encoder execution plus six passes was 520 ms for the quantum simulator, 331 ms for the classical gate and 277 ms for the plain head. These are local CPU measurements during an active experiment. They cannot predict physical quantum hardware performance.

## Secondary benchmark feasibility

The [iWildCam audit](results/iwildcam/) counted 201,399 training images from 36,292 sequences, including 69,469 empty images. Before detector filtering, 20,214 nonempty sequences fell in strata that could populate all three folds. The supplied v4 detector at 0.60 reduced this to 18,991. Another 288 qualifying sequences belonged to sparse strata. Excluding those groups can bias a rare-class analysis. Their counts are retained in the tables.

## Interpretation

The strongest practical observation is the sensitivity to occlusion and blur. The pilot's three categories, hand-annotated crops, frozen encoder and repeated small test samples limit broader conclusions. A larger study should measure review workload and calibration with verified infrared labels, v5a crops, ambiguous triggers and independent camera sequences. See [methods](METHODS.md) for exact settings and [paired results](results/pilot/paired.csv) for every control.


## Reproducibility check

A second evaluation of the same checkpoints reproduced all 451 rows of scores exactly after excluding elapsed time. The published timings come from the first run. This checks evaluation repeatability only. Four unit tests passed, and the saved-table checks independently recovered accuracy and coverage from the predictions.
