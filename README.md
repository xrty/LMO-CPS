# LMO-CPS: Length-Minimizing Ordinal Conformal Prediction Sets

Official code for the AAAI 2027 paper **Beyond Unimodality: Length-Minimizing
Ordinal Conformal Prediction Sets with Controlled Fragmentation** (LMO-CPS).

LMO-CPS generalizes min-CPS from a single mode-anchored interval to the shortest
union of at most `M` ordinal ranges covering a probability-mass target. The
frontier is solved exactly for every target by a length-indexed dynamic program,
calibrated by a label-level entry score (valid for any frozen score, with no
nestedness assumption), and projected to an output range budget `M'`. With
`M=1` and mode anchoring on, the predictor reduces exactly to min-CPS.

## Layout

```
LMO-CPS/
├── code/          Python modules, experiment drivers, and unit tests
├── data/          benchmark probability files (not tracked; see Data)
├── logs/          output dir for the run script
├── run_main.sh    SLURM launcher that reproduces every main-table row
└── README.md
```

## Dependencies

Python 3.9+ and NumPy. Nothing else.

## Tests

The method core is checked against brute-force oracles (K <= 12), including the
exact reduction to min-CPS at `M=1` with anchoring on (region, score, and full
pipeline level):

```bash
cd code
for t in test_*.py; do python "$t"; done   # every suite is self-checking
```

## Data

The benchmarks are consumed as pre-computed class-probability vectors (softmax
or random-forest posteriors); no raw images or identities are used. Data files
are **not** tracked in this repository. Place each dataset under `data/` at the
path below; `code/best_of_n.py` (`load_any`, `three_folds`) is the single data
hub and expects exactly these paths.

| `data/` folder                 | Dataset                       | Files                                              |
| :----------------------------- | :---------------------------- | :------------------------------------------------- |
| `avocado/files`                | Avocado Price                 | `score.npy`, `label.npy`, `perm_trial{0..9}.npy`   |
| `Pytorch-Age-Classifier/files` | UTKFace                       | `scores.npy`, `labels.npy`, `perm_trial{0..9}.npy` |
| `temperature/files`            | Electric Motor Temperature    | `score.npy`, `label.npy`, `perm_trial{0..9}.npy`   |
| `IMDB/OCP/files`               | IMDB-WIKI                     | `scores.npy`, `labels.npy`, `perm_trial{0..9}.npy` |
| `filghtPriceAll/files`         | Flight Price                  | `score.npy`, `label.npy`                           |
| `date_estimation/full`         | DEW (Date Estimation in Wild) | `scores.npy`, `labels.npy`                         |

Avocado, UTKFace, and Electric Motor Temperature are the original min-CPS
datasets (probability files and permutation splits from the min-CPS release).
Flight Price and DEW use seeded RNG splits.

## Reproducing the main table

The dataset argument is one of `avocado utkface imdb temperature flightpriceall dew`.

```bash
cd code
python main_experiment.py avocado 4    # LMO-CPS (best-of-N over M) and min-CPS rows
python baselines.py       avocado      # Naive CDF, Ordinal APS, WCRC, OPI/OPS, LAC rows
python min_rcps.py        avocado      # min-RCPS row (full lambda grid including 0)
```

All six datasets on a SLURM cluster: `sbatch run_main.sh`.

## Modules

| File | Role |
| :--- | :--- |
| `dp.py` | Length-indexed DP over unions of at most `M` non-adjacent intervals; full length–mass frontier, selected regions, deterministic Definition 1 tie-break. |
| `entry_score.py` | Label entry length and entry score `S_M(x,y)`; min-CPS cumulative-mass reference. |
| `calibration.py` | Split-conformal pipeline: freeze `S_M`, take `q_hat`, output `{y : S_M <= q_hat}`, optional projection. |
| `projection.py` | Minimal-superset projection to an output range budget `M'`. |
| `brute_force.py` | K <= 12 brute-force oracle used by the tests. |
| `multimodality.py` | Frozen peak/valley diagnostic for multimodality stratification. |
| `avocado_multiinterval.py` | Stratification (`compute_strata`) shared by the drivers. |
| `region_experiment.py` | Frontier hub and a verbatim min-CPS `sliding_window_predict_set`. |
| `best_of_n.py` | Data hub and best-of-N selection of `M` on the tuning fold. |
| `route_a.py` | Deployed label-level entry score, calibration, and projection statistics. |
| `main_experiment.py` | Assembles the LMO-CPS and min-CPS rows of the main table. |
| `baselines.py` | Naive CDF, Ordinal APS, WCRC, and Chakraborty OPI/OPS baselines. |
| `min_rcps.py` | min-RCPS baseline over the full length-penalty grid. |

## Notes

- `M` (score budget) and `M'` (output range budget) are independent. `M` defines
  the entry score, hence the coverage guarantee; `M'` controls only the final
  projection.
- The min-CPS `sliding_window_predict_set` and the OPI/OPS baselines are
  reimplementations of the original released code, so that every method is
  recalibrated on identical folds.

---
Developed with Claude (AI).
