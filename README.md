# qs-crc-ecg

Python code, trained models and experimental results for ECG screening on an edge device with risk control per signal-quality level.

## Folders
| Folder | Content |
|---|---|
| `Source_Code` | Numbered scripts, run in order |
| `Models` | 20 trained networks (5 seeds x server, edge, edge without distillation, edge trained without noise) |
| `Results` | Training logs, scores, evaluation files (JSON, NPZ) |
| `Tables` | Result tables (CSV) |

## Data
The datasets are not included. Download them into `Dataset/raw`:

| Dataset | Version | Link | Expected file |
|---|---|---|---|
| PTB-XL | 1.0.3 | https://doi.org/10.13026/kfzx-aw45 | `ptb-xl-1.0.3.zip` |
| Chapman-Shaoxing-Ningbo | 1.0.0 | https://doi.org/10.13026/wgex-er52 | `ecg-arrhythmia-1.0.0.zip` |
| MIT-BIH Noise Stress Test Database | 1.0.0 | https://doi.org/10.13026/C2HS3T | `em`, `bw`, `ma` (`.dat`, `.hea`) |

The score files in `Results` are derived from PTB-XL and Chapman-Shaoxing-Ningbo.

## Run
```
pip install -r requirements.txt
cd Source_Code
python 01_prepare_data.py ptbxl
python 01_prepare_data.py chapman
python 01_prepare_data.py noise
python test_rules.py                  # unit tests of the calibration rules
python 02_train.py cloud SEED         # SEED = 0..4; run the server model first (teacher)
python 02_train.py edge SEED
python 02_train.py edge SEED nokd
python 02_train.py edge SEED cleancls
python 03_score.py edge
python 03_score.py edgeclean
python 04_evaluate.py SEED edge
python 04_evaluate.py SEED edgeclean
python 05_figures.py                  # tables, numbers.json, plots
python 06_verify.py                   # recomputation from the scores
python 07_replicate_rules.py edge SEED 200   # second implementation of all rules
```
`05_figures.py`, `06_verify.py` and `07_replicate_rules.py` need only the files in this repository; the other scripts need the datasets.

## Environment
Python 3.12, Windows 11, Intel i9-9980HK, 16 GB RAM, NVIDIA RTX 2080 Max-Q (8 GB). Training is seeded, but results on other hardware may differ slightly.

## Limits
Int8 arithmetic is simulated. Real noise is mixed with clinical ECG by software. Latency and energy were not measured.

## Licence
The code is released under the MIT License (see `LICENSE`). The datasets keep their own licences.
