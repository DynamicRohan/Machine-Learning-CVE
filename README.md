# Machine-Learning-CVE

Code and outputs for the paper **"Kernel PCA-Based Feature Extraction and Comparative Machine Learning for Multi-Class Network Intrusion Detection"** (Suriya Prakash J, Rohanjeet Kumar Bhartiya, Kunal Tiwari).

The study compares 5 two-component projections (linear, cosine, RBF, polynomial, sigmoid) × 5 classifiers (Logistic Regression, Elastic Net, AdaBoost, SVM, MLP) × 3 test fractions (0.2, 0.4, 0.6) = **75 configurations** on three CICIDS2017 files, and adds a raw-feature baseline, a decision tree, rebalancing experiments and a five-seed check.

## Data (not included)
CICIDS2017 is available from its original source (Canadian Institute for Cybersecurity, University of New Brunswick). Files used:
`Tuesday-WorkingHours`, `Wednesday-workingHours`, `Thursday-WorkingHours-Morning-WebAttacks` (the `.pcap_ISCX.csv` files; 1,308,978 records, 78 features, 11 classes).
Place the CSV files in one folder and edit `DATA_DIR` (and `FILES` if your file names differ) at the top of each script. The scripts contain `DATA_DIR = '/mnt/user-data/uploads/'`, which is the path used in the original sandbox.

## Repository contents
| Path | Content |
|---|---|
| `codes/` | One script per run (75), in two folders: `exact_full_data_linear_cosine/` (30) and `subsampled_rbf_poly_sigmoid/` (45) |
| `outputs/` | One text output per run (75), same file names as the scripts. Each file holds the run header with fit+predict time, the **confusion matrix** (rows = true class, columns = predicted class) and the **class-wise precision / recall / F1 report** |
| `summary_all_75_runs.csv`, `Test_Results_KernelPCA.xlsx` | Accuracy, weighted precision/recall/F1 and run time for all 75 runs (workbook also has per-class values) |
| `additional_experiments/kaggle_experiments.py` | Script for the additional experiments (raw 78-feature baseline, decision tree, rebalancing, seeds) with training-only imputation |
| `additional_experiments/baseline_rebalancing_tree/` | Outputs of that script for seed 0 (`results_summary.csv`, one `.txt` and one confusion-matrix `.csv` per run) |
| `additional_experiments/seeds_1_to_4/` | Outputs for the two-component MLP with seeds 1–4 |

Class order in every confusion matrix: BENIGN, DoS GoldenEye, DoS Hulk, DoS Slowhttptest, DoS slowloris, FTP-Patator, Heartbleed, SSH-Patator, Web Attack – Brute Force, Web Attack – SQL Injection, Web Attack – XSS.

## The 75 archived runs
- Projections: linear = PCA (full training set); cosine = PCA on L2-normalised rows (full training set); RBF (γ = 15), polynomial and sigmoid Kernel PCA are fitted on a stratified subsample of 10,000 training rows and then applied to all rows (**approximate**, because an exact fit needs an n × n kernel matrix of several TB).
- Classifiers: LogReg, ElasticNet (saga, l1_ratio = 0.5), AdaBoost, SVM (trained on a stratified 20,000-row subsample, tested on the full test part), MLP (max_iter = 200). Seed 0 everywhere.
- **Imputation:** these runs fill the missing values (1,696 records in Flow Bytes/s and Flow Packets/s) with the column mean computed **before** the train–test split, so the scores are not strictly leakage-free. The additional experiments use training-only imputation.
- Environment: cloud sandbox (one CPU core, about 4 GB RAM, no internet), scikit-learn 1.8.0.
- **Verification:** the per-run scripts were generated from the same logic as the combined scripts that produced the outputs. Four of them were re-executed and matched the stored outputs exactly (LogReg_cosine_test0.6, SVM_linear_test0.2, LogReg_sigmoid_test0.6, SVM_sigmoid_test0.6); the rest were syntax-checked only.

## Additional experiments (corrected pipeline)
`additional_experiments/kaggle_experiments.py` splits first, imputes with training means only, standardises on the training part, and uses a two-component linear PCA where a projection is used. Flags at the top of the script switch the experiments on or off (`RUN_BASELINE`, `RUN_TREE`, `RUN_IMBALANCE`, `RUN_SEEDS`, `RUN_RF`). The stored results were produced in a Kaggle notebook (4 CPU cores; Python 3.13.18, NumPy 2.1.3, pandas 2.3.3, scikit-learn 1.6.1) with test fraction 0.2. `baseline_rebalancing_tree/` was produced with the default flags (`RUN_SEEDS = False`); `seeds_1_to_4/` was produced with the same script by setting `RUN_SEEDS = True` and the other four flags to `False`. To run it elsewhere, change `PREFERRED_DIR` at the top of the script to the folder holding the CICIDS2017 CSV files.

Printed in the run log and not stored in the result files: PCA-2 explained variance for seed 0 = [0.2529, 0.1095] (sum 0.3624); for seed 1 = [0.2529, 0.1063] (sum 0.3592).

## Where each paper result comes from
| Paper item | File |
|---|---|
| Tables 5 and 6 (accuracy of the 75 runs, run times) | `summary_all_75_runs.csv`, `Test_Results_KernelPCA.xlsx` |
| Table 7 and Fig. 2 (best archived configuration, MLP / linear / 0.2) | `outputs/exact_full_data_linear_cosine/0.2_linear_MLP.txt` |
| Table 8, Fig. 3, rebalancing and decision-tree results | `additional_experiments/baseline_rebalancing_tree/results_summary.csv` and the `.txt` files there |
| Two-component MLP, seed 0 (corrected pipeline) | `MLP_PCA2_seed0.txt` in `baseline_rebalancing_tree/` |
| Seeds 1–4 (mean ± SD over five seeds) | `additional_experiments/seeds_1_to_4/` |

The first corrected rerun of the best configuration (95.44%, scikit-learn 1.8.0) was run separately in a sandbox and is reported in the paper.

## Reproducing
```
pip install -r requirements.txt
# edit DATA_DIR in a script, then e.g.
python codes/exact_full_data_linear_cosine/0.2_linear_MLP.py
```
The MLP runs take from several minutes to about an hour on one CPU core.
