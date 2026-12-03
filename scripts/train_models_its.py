"""
train_models_its.py  (ITS fish classifier, FISHNET-META process, 06.11.2026)
Input : CRABS tab file (accession, name, taxid, kingdom, phylum, class, order, family, genus, species, sequence)
CV    : 10-fold stratified cross-validation (genus-stratified, as FISHNET-META); inside each fold
        10% of the training part is held out for validation / early stopping
Models: CNN and DBN on FCGR images, k = 8 by default -> <METHOD>_k<K>_fold<F>.keras, BEST_METHOD_k<K>.json
Output layout matches classify_unknown_dl_7.2.2026.py (--fold all / best).
Carried over from train_models_atlantic.py: deterministic tree, FCGR encoding, generator, model
definitions, callbacks (mode='max'), Keras 3 metric dictionary, thread limits.
Fixed: reads CRABS file directly; holdout metrics read correctly under Keras 3; vectorised FCGR
(identical output); float32 softmax heads; per-fold and summary metrics written to CSV.
"""

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "8")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "8")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import gc
import json
import math
import pickle
import logging
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, KFold, train_test_split

from tensorflow.keras import layers, Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import Callback, EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# ============================ CONFIG ============================
BASE_PATH = Path(os.environ.get("BASE_PATH", "/home/injamam/scratch/its_royce"))
INPUT_DEFAULT = str(BASE_PATH / "ITS_FISH_dereplicated.txt")
OUT_NAME = "ITS_CV"
DIRS = {
    "PARSED": BASE_PATH / OUT_NAME / "parsed_files",
    "MODELS_DL": BASE_PATH / OUT_NAME / "models",
    "CV": BASE_PATH / OUT_NAME / "results",
}
RANKS = ["kingdom", "phylum", "class", "order", "family", "genus", "species"]
SUPPORTED_METHODS = ["CNN", "DBN"]
DEFAULT_N_FOLDS = 10
KINGDOM_BY_PHYLUM = {"Chordata": "Metazoa"}

gpus = tf.config.list_physical_devices("GPU")
if gpus:
    for gpu in gpus:
        try: tf.config.experimental.set_memory_growth(gpu, True)
        except Exception: pass
    try: tf.keras.mixed_precision.set_global_policy("mixed_float16")
    except Exception: pass

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Trainer")


def free_ram():
    try: tf.keras.backend.clear_session()
    except Exception: pass
    gc.collect()


# ============================ DATA + DETERMINISTIC TREE ============================
@dataclass
class TaxonomyTree:
    ranks: List[str]
    mappings: Dict[str, Dict[str, int]]
    inv_mappings: Dict[str, Dict[int, str]]
    child_to_parent: Dict[str, Dict[int, int]]
    parent_to_children: Dict[str, Dict[int, List[int]]]

    def save(self, path: Path) -> None:
        with open(path, "wb") as f: pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)


def _clean(v: str) -> str:
    v = (v or "").strip()
    return v if v and v != "NA" else "Unknown"


def load_crabs(path: Path):
    """Read the CRABS tab file. Returns accessions, sequences, lineages (7 ranks)."""
    accs, seqs, lineages = [], [], []
    skipped = 0
    with open(path) as fh:
        for line in fh:
            p = line.rstrip("\n\r").split("\t")
            if len(p) != 11 or not p[10].strip():
                skipped += 1
                continue
            lin = [_clean(x) for x in p[3:10]]
            if lin[0] == "Unknown":
                lin[0] = KINGDOM_BY_PHYLUM.get(lin[1], "Unknown")
            accs.append(p[0].strip())
            seqs.append(p[10].strip().upper().replace("U", "T"))
            lineages.append(lin)
    logger.info(f"Loaded {len(seqs)} sequences ({skipped} malformed lines skipped)")
    return accs, seqs, lineages


def build_tree(lineages) -> TaxonomyTree:
    unique_names = {r: set() for r in RANKS}
    for lin in lineages:
        for i, r in enumerate(RANKS): unique_names[r].add(lin[i])
    mappings = {r: {} for r in RANKS}
    inv = {r: {} for r in RANKS}
    for r in RANKS:
        for idx, name in enumerate(sorted(unique_names[r])):
            mappings[r][name] = idx
            inv[r][idx] = name
    child_to_parent = {r: {} for r in RANKS}
    pcs = {r: {} for r in RANKS}
    for lin in lineages:
        for i in range(1, 7):
            pr, cr = RANKS[i - 1], RANKS[i]
            pidx, cidx = mappings[pr][lin[i - 1]], mappings[cr][lin[i]]
            child_to_parent[cr].setdefault(cidx, pidx)
            pcs[cr].setdefault(pidx, set()).add(cidx)
    parent_to_children = {r: {k: sorted(v) for k, v in pcs[r].items()} for r in RANKS}
    return TaxonomyTree(RANKS, mappings, inv, child_to_parent, parent_to_children)


# ============================ FCGR & GENERATOR ============================
_XB = np.zeros(256, dtype=np.int64); _YB = np.zeros(256, dtype=np.int64); _OK = np.zeros(256, dtype=bool)
for _c, _x, _y in (("A", 1, 0), ("C", 1, 1), ("G", 0, 1), ("T", 0, 0)):
    _XB[ord(_c)], _YB[ord(_c)], _OK[ord(_c)] = _x, _y, True


def fcgr_cpu(seq: str, k: int) -> np.ndarray:
    """Vectorised FCGR; identical output to the original loop version."""
    size = 1 << k
    mat = np.zeros((size, size), dtype=np.float32)
    n = len(seq)
    if n < k: return mat
    b = np.frombuffer(seq.encode("ascii", "replace"), dtype=np.uint8)
    w = (1 << np.arange(k - 1, -1, -1)).astype(np.int64)
    sw = np.lib.stride_tricks.sliding_window_view
    x = sw(_XB[b], k) @ w
    y = sw(_YB[b], k) @ w
    valid = sw(_OK[b], k).all(axis=1)
    np.add.at(mat, (y[valid], x[valid]), 1.0)
    mx = float(mat.max())
    if mx > 0: mat /= mx
    return mat


_RC = str.maketrans("ACGTRYSWKMBDHVN", "TGCAYRSWMKVHDBN")
def revcomp(s: str) -> str:
    return s.translate(_RC)[::-1]


def mutate(seq: str, rng: np.random.Generator, sub=0.02, indel=0.01, trim=0.05) -> str:
    """Nanopore-like noise: substitutions, small indels, random end trimming."""
    b = list(seq)
    for i in range(len(b)):
        r = rng.random()
        if r < sub:
            b[i] = "ACGT"[rng.integers(4)]
        elif r < sub + indel / 2:
            b[i] = ""
        elif r < sub + indel:
            b[i] = b[i] + "ACGT"[rng.integers(4)]
    out = "".join(b)
    a = int(rng.integers(0, max(1, int(len(out) * trim))))
    z = int(rng.integers(0, max(1, int(len(out) * trim))))
    return out[a: len(out) - z] if len(out) - a - z > 50 else out


class MultiOutputGenerator(tf.keras.utils.Sequence):
    def __init__(self, seqs, lineages, tree, k, batch_size, indices, shuffle=True, augment_rc=False,
                 augment=0, sample_weight=None, seed=42, **kwargs):
        super().__init__(**kwargs)
        self.seqs, self.lineages, self.tree, self.k = seqs, lineages, tree, k
        self.batch_size = batch_size
        base = np.array(indices)
        # (sequence index, copy number); copy 0 is the untouched sequence, copies >0 are error-injected
        self.items = np.array([(i, c) for i in base for c in range(augment + 1)], dtype=np.int64)
        self.shuffle, self.augment_rc = shuffle, augment_rc
        self.sample_weight = sample_weight  # dict rank -> per-sequence weight array, or None
        self.rng = np.random.default_rng(seed)
        self.on_epoch_end()

    def __len__(self): return int(math.ceil(len(self.items) / self.batch_size))

    def __getitem__(self, idx):
        batch = self.items[idx * self.batch_size: (idx + 1) * self.batch_size]
        h = 2 ** self.k
        X = np.zeros((len(batch), h, h, 1), dtype=np.float32)
        Y = {r: np.zeros((len(batch),), dtype=np.int32) for r in RANKS}
        W = {r: np.ones((len(batch),), dtype=np.float32) for r in RANKS}
        for i, (bi, copy) in enumerate(batch):
            seq = self.seqs[bi]
            if copy > 0: seq = mutate(seq, self.rng)
            if self.augment_rc and self.rng.random() < 0.5: seq = revcomp(seq)
            X[i, :, :, 0] = fcgr_cpu(seq, self.k)
            lin = self.lineages[bi]
            for j, r in enumerate(RANKS):
                Y[r][i] = self.tree.mappings[r][lin[j]]
                if self.sample_weight is not None: W[r][i] = self.sample_weight[r][bi]
        if self.sample_weight is None:
            return X, Y
        # Keras 3 wants sample weights in output order (list), not keyed by name
        return X, Y, tuple(W[r] for r in RANKS)

    def on_epoch_end(self):
        if self.shuffle: self.rng.shuffle(self.items)


# ============================ METRICS ============================
def predict_all(model, gen):
    y_true = {r: [] for r in RANKS}; y_pred = {r: [] for r in RANKS}
    for i in range(len(gen)):
        x, y = gen[i]
        outs = model.predict_on_batch(x)
        for j, r in enumerate(RANKS):
            logits = outs[r] if isinstance(outs, dict) else outs[j]
            y_true[r].extend(y[r]); y_pred[r].extend(np.argmax(logits, axis=1))
    return {r: np.array(v) for r, v in y_true.items()}, {r: np.array(v) for r, v in y_pred.items()}


class MetricsCallback(Callback):
    def __init__(self, val_data):
        super().__init__()
        self.val_data = val_data

    def on_epoch_end(self, epoch, logs=None):
        yt, yp = predict_all(self.model, self.val_data)
        print(f"\n[Epoch {epoch+1} Report]")
        for r in ["genus", "species"]:
            p, rc, f1, _ = precision_recall_fscore_support(yt[r], yp[r], average="macro", zero_division=0)
            print(f"  > {r.upper():<8} | F1: {f1:.4f} | Prec: {p:.4f} | Rec: {rc:.4f}")
        print("-" * 40)


# ============================ MODELS ============================
def build_model(method, k, tree):
    inp = layers.Input(shape=(2**k, 2**k, 1))
    x = inp
    lr, drop = 1e-3, 0.3

    if method == "CNN":
        f1 = 32
        x = layers.Conv2D(f1, (3, 3), activation="relu", padding="same")(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Conv2D(f1 * 2, (3, 3), activation="relu", padding="same")(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Flatten()(x)
        x = layers.Dense(512, activation="relu")(x)
    elif method == "DBN":
        x = layers.Flatten()(x)
        units = 1024
        x = layers.Dense(units, activation="relu")(x)
        x = layers.Dropout(drop)(x)
        x = layers.Dense(units // 2, activation="relu")(x)
    else:
        raise ValueError(f"Unsupported method {method}")

    x = layers.Dropout(drop)(x)
    outs = [layers.Dense(len(tree.mappings[r]), activation="softmax", name=r, dtype="float32")(x) for r in RANKS]
    model = Model(inputs=inp, outputs=outs, name=method)
    losses = {r: "sparse_categorical_crossentropy" for r in RANKS}
    weights = {"kingdom": 1.0, "phylum": 1.0, "class": 1.0, "order": 1.0, "family": 1.0, "genus": 1.0, "species": 1.5}
    # explicit sparse accuracy: plain "accuracy" is mis-resolved for ranks with a single class
    metrics = {r: [tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")] for r in RANKS}
    model.compile(optimizer=Adam(lr), loss=losses, loss_weights=weights, metrics=metrics)
    return model


def make_sample_weights(lineages, tree, train_idx, cap=20.0):
    """Inverse-frequency weight per rank, normalised to mean 1 over the training set, capped."""
    weights = {}
    for j, r in enumerate(RANKS):
        labels = np.array([tree.mappings[r][lineages[i][j]] for i in range(len(lineages))])
        counts = np.bincount(labels[train_idx], minlength=len(tree.mappings[r])).astype(np.float64)
        counts[counts == 0] = 1.0
        w = 1.0 / counts
        w = w / w[labels[train_idx]].mean()
        w = np.minimum(w, cap)
        weights[r] = w[labels].astype(np.float32)
    return weights


# ============================ MAIN ============================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=INPUT_DEFAULT)
    ap.add_argument("--k", default="8")
    ap.add_argument("--method", default="all")
    ap.add_argument("--folds", type=int, default=DEFAULT_N_FOLDS)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fold_ids", default="", help="comma-separated folds to train; empty = all")
    ap.add_argument("--augment", type=int, default=0, help="error-injected copies per training sequence (0 = off)")
    ap.add_argument("--class_weight", action="store_true", help="inverse-frequency sample weights per rank")
    ap.add_argument("--patience", type=int, default=8)
    args = ap.parse_args()
    only = {int(x) for x in args.fold_ids.split(",") if x.strip()}

    np.random.seed(args.seed); tf.random.set_seed(args.seed)
    for p in DIRS.values(): Path(p).mkdir(parents=True, exist_ok=True)

    accs, seqs, lineages = load_crabs(Path(args.input))
    tree = build_tree(lineages)
    tree.save(DIRS["PARSED"] / "taxonomy_tree.pkl")
    logger.info("Classes per rank: " + ", ".join(f"{r}={len(tree.mappings[r])}" for r in RANKS))

    # ---- stratification (as FISHNET-META): genus, rare genera pooled ----
    y_strat = np.array([tree.mappings["genus"][l[5]] for l in lineages])
    v, c = np.unique(y_strat, return_counts=True)
    y_strat[np.isin(y_strat, v[c < args.folds])] = -1
    if len(np.unique(y_strat)) > 1:
        splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    else:
        splitter = KFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    folds = list(splitter.split(seqs, y_strat))
    fold_of = np.full(len(seqs), -1)
    for fid, (_, te) in enumerate(folds): fold_of[te] = fid
    pd.DataFrame({"accession": accs, "species": [l[6] for l in lineages],
                  "length": [len(s) for s in seqs], "test_fold": fold_of}).to_csv(DIRS["PARSED"] / "folds.tsv", sep="\t", index=False)

    ks = [int(x) for x in args.k.split(",") if x.strip()]
    methods = SUPPORTED_METHODS if args.method == "all" else [args.method]
    metrics_csv = DIRS["CV"] / "cv_fold_metrics.csv"

    for k in ks:
        best_method, best_score, best_fold = None, -1.0, -1
        for m in methods:
            for fold_id, (train_full_idx, test_idx) in enumerate(folds):
                if only and fold_id not in only: continue
                model_path = DIRS["MODELS_DL"] / f"{m}_k{k}_fold{fold_id}.keras"
                if model_path.exists():
                    logger.info(f"Skipping {model_path.name} (exists)")
                    continue
                tr_idx, val_idx = train_test_split(train_full_idx, test_size=0.1, random_state=args.seed)
                logger.info(f"Training {m} K={k} Fold={fold_id}  train={len(tr_idx)} x{args.augment+1} val={len(val_idx)} test={len(test_idx)} class_weight={args.class_weight}")

                sw = make_sample_weights(lineages, tree, tr_idx) if args.class_weight else None
                t_gen = MultiOutputGenerator(seqs, lineages, tree, k, args.batch_size, tr_idx, augment_rc=True,
                                             augment=args.augment, sample_weight=sw, seed=args.seed + fold_id)
                v_gen = MultiOutputGenerator(seqs, lineages, tree, k, args.batch_size, val_idx, shuffle=False)
                te_gen = MultiOutputGenerator(seqs, lineages, tree, k, args.batch_size, test_idx, shuffle=False)

                model = build_model(m, k, tree)
                ckpt = ModelCheckpoint(str(model_path), monitor="val_species_accuracy", save_best_only=True, mode="max")
                es = EarlyStopping(monitor="val_species_accuracy", patience=args.patience, restore_best_weights=True, mode="max")
                rlr = ReduceLROnPlateau(monitor="val_species_accuracy", factor=0.5, patience=3, mode="max")
                hist = model.fit(t_gen, validation_data=v_gen, epochs=args.epochs,
                                 callbacks=[ckpt, es, rlr, MetricsCallback(v_gen)], verbose=2)
                pd.DataFrame(hist.history).to_csv(DIRS["CV"] / f"history_{m}_k{k}_fold{fold_id}.csv", index_label="epoch")

                logger.info("Evaluating on holdout fold...")
                yt, yp = predict_all(model, te_gen)
                row = {"method": m, "k": k, "fold": fold_id, "n_train": len(tr_idx), "n_val": len(val_idx),
                       "n_test": len(test_idx), "epochs_run": len(hist.history["loss"])}
                for r in RANKS:
                    _, _, f1, _ = precision_recall_fscore_support(yt[r], yp[r], average="macro", zero_division=0)
                    row[f"{r}_accuracy"] = float((yt[r] == yp[r]).mean())
                    row[f"{r}_macroF1"] = float(f1)
                pd.DataFrame([row]).to_csv(metrics_csv, mode="a", header=not metrics_csv.exists(), index=False)
                inv = tree.inv_mappings
                pd.DataFrame({"accession": np.array(accs)[test_idx],
                              **{f"true_{r}": [inv[r][int(x)] for x in yt[r]] for r in RANKS},
                              **{f"pred_{r}": [inv[r][int(x)] for x in yp[r]] for r in RANKS}}
                             ).to_csv(DIRS["CV"] / f"holdout_predictions_{m}_k{k}_fold{fold_id}.tsv", sep="\t", index=False)
                score = row["species_accuracy"]
                logger.info(f"Fold {fold_id} {m} K={k}  genus={row['genus_accuracy']:.4f}  species={score:.4f}")
                del model
                free_ram()

        # ---- summary over folds + best model (recomputed from the CSV so resumed runs are included) ----
        if metrics_csv.exists():
            df = pd.read_csv(metrics_csv)
            df = df[df["k"] == k]
            summ = df.groupby("method")[[c for c in df.columns if c.endswith("_accuracy") or c.endswith("_macroF1")]].agg(["mean", "std"])
            summ.columns = ["_".join(c) for c in summ.columns]
            summ.to_csv(DIRS["CV"] / f"cv_summary_k{k}.csv")
            logger.info("\n" + summ[[c for c in summ.columns if c.startswith(("genus_accuracy", "species_accuracy"))]].round(4).to_string())
            top = df.sort_values("species_accuracy", ascending=False).iloc[0]
            best_method, best_fold, best_score = str(top["method"]), int(top["fold"]), float(top["species_accuracy"])
            with open(DIRS["MODELS_DL"] / f"BEST_METHOD_k{k}.json", "w") as f:
                json.dump({"method": best_method, "fold": best_fold, "score": best_score}, f)
            logger.info(f"BEST k={k}: {best_method} fold {best_fold} species_acc={best_score:.4f}")
    logger.info("Done. Results in " + str(DIRS["CV"]))


if __name__ == "__main__":
    main()
