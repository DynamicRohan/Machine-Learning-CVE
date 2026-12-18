"""CICIDS2017 (Tue + Wed + Thu-morning): raw-feature baseline vs 2-component linear PCA,
with training-only imputation (leak-free). Built for Kaggle notebooks.

HOW TO USE (Kaggle):
  Cell 1 (optional, to match the original run):  !pip install -q scikit-learn==1.8.0
  Cell 2: paste this whole file, edit the flags below if needed, run.
  Use "Save & Run All (Commit)" so it keeps running if you close the tab.
  Results are written to /kaggle/working as soon as each model finishes.

Flags (edit here):
"""
import os, sys, time, glob, gc
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             balanced_accuracy_score, matthews_corrcoef,
                             classification_report, confusion_matrix)

RUN_BASELINE  = True    # LogReg + MLP on raw 78 features AND on PCA-2 (matched control)
RUN_TREE      = True    # Decision Tree on raw features (fast reference model)
RUN_IMBALANCE = True    # class-weighted LogReg + rebalanced-training MLP
RUN_SEEDS     = False   # MLP on PCA-2 with seeds 1-4 (set True, ideally in a 2nd notebook)
RUN_RF        = False   # small Random Forest on raw features (slow on few cores)
SEEDS = [1, 2, 3, 4]
CAP, FLOOR = 20000, 2000          # rebalancing: cap big classes, lift small ones (training set only)
SMOKE = os.environ.get("SMOKE", "0") == "1"   # tiny test run; leave off for real runs

PREFERRED_DIR = "/kaggle/input/datasets/rohanjeet67/cicids2017-dataset"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("./out")
os.makedirs(OUT, exist_ok=True)

EXPECTED_ROWS = 1_308_978
EXPECTED = {"BENIGN": 1040291, "DoS Hulk": 231073, "DoS GoldenEye": 10293, "FTP-Patator": 7938,
            "SSH-Patator": 5897, "DoS slowloris": 5796, "DoS Slowhttptest": 5499,
            "Heartbleed": 11}


def find_files():
    roots = [PREFERRED_DIR, "/kaggle/input", "/mnt/user-data/uploads"]
    cands = []
    for r in roots:
        cands += glob.glob(os.path.join(r, "**", "*.csv"), recursive=True)
    cands = sorted(set(cands))

    def pick(*keys):
        m = [c for c in cands if all(k in os.path.basename(c).lower() for k in keys)]
        if not m:
            raise FileNotFoundError(f"No CSV with {keys} found. CSVs seen: {cands[:20]}")
        return m[0]
    return [pick("tuesday"), pick("wednesday"), pick("thursday", "morning")]


def read_csv(f):
    try:
        return pd.read_csv(f, low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(f, low_memory=False, encoding="latin-1")


def load():
    files = find_files()
    print("Using files:"); [print("  ", f) for f in files]
    Xs, ys = [], []
    for f in files:
        d = read_csv(f)
        d.columns = d.columns.str.strip()
        ys.append(d.iloc[:, -1].astype(str).str.strip().values)
        Xs.append(d.iloc[:, :-1].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64))
        del d; gc.collect()
    X = np.concatenate(Xs); y = np.concatenate(ys); del Xs, ys
    print("Rows:", X.shape[0], "features:", X.shape[1])
    vc = pd.Series(y).value_counts()
    print(vc.to_string())
    if X.shape[0] != EXPECTED_ROWS and not SMOKE:
        print(f"\n!!! WARNING: expected {EXPECTED_ROWS} rows, got {X.shape[0]}. "
              "This Kaggle copy may differ from the files used in the paper. Check before using results.\n")
    for k, v in EXPECTED.items():
        got = int(vc.get(k, -1))
        if got != v and not SMOKE:
            print(f"!!! WARNING: class '{k}' expected {v}, got {got}")
    X[~np.isfinite(X)] = np.nan
    vcs = pd.Series(y).value_counts()
    keep = ~np.isin(y, vcs[vcs < 2].index)
    X, y = X[keep], y[keep]
    if SMOKE:   # tiny stratified-ish subsample for a quick end-to-end test
        rng = np.random.default_rng(0)
        cnt = pd.Series(y).value_counts()
        sel = np.zeros(len(y), bool)
        for c, n in cnt.items():
            idx = np.where(y == c)[0]
            sel[idx if n < 5000 else rng.choice(idx, 2000, replace=False)] = True
        X, y = X[sel], y[sel]
        print("SMOKE subsample:", X.shape)
    le = LabelEncoder(); yi = le.fit_transform(y)
    print("Classes:", list(enumerate(le.classes_)))
    return X, yi, list(le.classes_)


def prepare(X, y, seed, test_size=0.2):
    """split first; impute with TRAINING means only; scale on training only; PCA-2 on training only"""
    tr, te = train_test_split(np.arange(len(y)), test_size=test_size, random_state=seed, stratify=y)
    Xtr, Xte = X[tr].copy(), X[te].copy()
    means = np.nanmean(Xtr, axis=0)
    for A in (Xtr, Xte):
        r, c = np.where(np.isnan(A)); A[r, c] = means[c]
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    pca = PCA(n_components=2, random_state=seed).fit(Xtr)
    print(f"[seed {seed}] train {Xtr.shape[0]}, test {Xte.shape[0]}; PCA-2 explained variance "
          f"{pca.explained_variance_ratio_.round(4)} (sum {pca.explained_variance_ratio_.sum():.4f})")
    return dict(Xtr=Xtr, Xte=Xte, Ptr=pca.transform(Xtr), Pte=pca.transform(Xte),
                ytr=y[tr], yte=y[te], evr=pca.explained_variance_ratio_)


ROWS = []


def evaluate(tag, clf, Xtr, ytr, Xte, yte, classes, note=""):
    print(f"\n===== {tag} =====  (train {Xtr.shape}, test {Xte.shape})", flush=True)
    t0 = time.time(); clf.fit(Xtr, ytr); fit_s = time.time() - t0
    t0 = time.time(); pred = clf.predict(Xte); pred_s = time.time() - t0
    labels = list(range(len(classes)))
    cm = confusion_matrix(yte, pred, labels=labels)
    rep = classification_report(yte, pred, labels=labels, target_names=classes, digits=4, zero_division=0)
    row = dict(run=tag, accuracy=accuracy_score(yte, pred),
               weighted_precision=precision_score(yte, pred, average="weighted", zero_division=0),
               weighted_f1=f1_score(yte, pred, average="weighted", zero_division=0),
               macro_precision=precision_score(yte, pred, average="macro", zero_division=0),
               macro_recall=recall_score(yte, pred, average="macro", zero_division=0),
               macro_f1=f1_score(yte, pred, average="macro", zero_division=0),
               balanced_accuracy=balanced_accuracy_score(yte, pred),
               mcc=matthews_corrcoef(yte, pred), fit_seconds=round(fit_s, 1),
               predict_seconds=round(pred_s, 1), n_iter=getattr(clf, "n_iter_", None),
               train_rows=Xtr.shape[0], note=note)
    ROWS.append(row)
    pd.DataFrame(ROWS).to_csv(os.path.join(OUT, "results_summary.csv"), index=False)
    np.savetxt(os.path.join(OUT, f"confusion_{tag}.csv"), cm, fmt="%d", delimiter=",")
    with open(os.path.join(OUT, f"{tag}.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"RUN: {tag}  sklearn {sklearn.__version__}  fit {fit_s:.0f}s predict {pred_s:.0f}s  {note}\n")
        fh.write("Classes (row/col order): " + "; ".join(f"{i}={c}" for i, c in enumerate(classes)) + "\n")
        fh.write("Confusion Matrix:\n" + np.array2string(cm, max_line_width=250) + "\n\n")
        fh.write("\n".join(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}" for k, v in row.items()))
        fh.write("\n\nClassification Report:\n" + rep)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    print(rep, flush=True)
    return pred


def mlp(seed=0, verbose=True):
    return MLPClassifier(random_state=seed, max_iter=5 if SMOKE else 200, verbose=verbose)


def rebalance_idx(y, seed=0):
    rng = np.random.default_rng(seed); parts = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        if len(idx) > CAP:
            idx = rng.choice(idx, CAP, replace=False)
        elif len(idx) < FLOOR:
            idx = rng.choice(idx, FLOOR, replace=True)
        parts.append(idx)
    return np.concatenate(parts)


if __name__ == "__main__":
    print("python", sys.version.split()[0], "| numpy", np.__version__, "| pandas", pd.__version__,
          "| scikit-learn", sklearn.__version__, "| cpus", os.cpu_count())
    X, y, classes = load()
    d = prepare(X, y, seed=0)
    Xtr, Xte, Ptr, Pte, ytr, yte = d["Xtr"], d["Xte"], d["Ptr"], d["Pte"], d["ytr"], d["yte"]

    if RUN_BASELINE:    # quick ones first, longest (raw MLP) last
        evaluate("LogReg_PCA2", LogisticRegression(random_state=0, max_iter=1000), Ptr, ytr, Pte, yte, classes)
        evaluate("LogReg_raw78", LogisticRegression(random_state=0, max_iter=1000), Xtr, ytr, Xte, yte, classes)
        evaluate("MLP_PCA2_seed0", mlp(0), Ptr, ytr, Pte, yte, classes, "matched control, seed 0")
        evaluate("MLP_raw78", mlp(0), Xtr, ytr, Xte, yte, classes, "no projection")
    if RUN_TREE:
        evaluate("DecisionTree_raw78", DecisionTreeClassifier(random_state=0), Xtr, ytr, Xte, yte, classes)
    if RUN_RF:
        evaluate("RandomForest50_raw78", RandomForestClassifier(n_estimators=50, n_jobs=-1, random_state=0),
                 Xtr, ytr, Xte, yte, classes)
    if RUN_IMBALANCE:
        evaluate("LogReg_PCA2_balanced", LogisticRegression(random_state=0, max_iter=1000, class_weight="balanced"),
                 Ptr, ytr, Pte, yte, classes, "class_weight=balanced")
        sel = rebalance_idx(ytr)
        evaluate("MLP_PCA2_rebalanced", mlp(0), Ptr[sel], ytr[sel], Pte, yte, classes,
                 f"train rebalanced: cap {CAP}, floor {FLOOR}; test untouched")
        evaluate("MLP_raw78_rebalanced", mlp(0), Xtr[sel], ytr[sel], Xte, yte, classes,
                 f"train rebalanced: cap {CAP}, floor {FLOOR}; test untouched")
    if RUN_SEEDS:
        for s in SEEDS:
            del d; gc.collect()
            d = prepare(X, y, seed=s)
            evaluate(f"MLP_PCA2_seed{s}", mlp(s), d["Ptr"], d["ytr"], d["Pte"], d["yte"], classes,
                     f"seed {s} changes split, PCA and MLP init")
    print("\nDONE. Files in", OUT)
    if ROWS:
        print(pd.DataFrame(ROWS).drop(columns=["note"]).round(4).to_string(index=False))
