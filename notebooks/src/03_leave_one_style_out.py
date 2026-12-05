# %% [markdown]
# # Notebook 03: leave one injection style out (CPU)
#
# Question a reviewer will ask: does a high AUC only mean the probe has seen the same injection templates before?
#
# In notebook 02 the test injections are **unseen templates**, but every **style** (override, addon, fake_system, social, hijack) is still in training, because 2 of the 8 templates per style are held out and the other 6 are trained on. This notebook removes one whole style from training and tests on it.
#
# For each data seed (0 to 4), each condition (original, length_controlled) and each style S:
# - **Training:** the same 400 training paragraphs as notebook 02 for that data seed, minus every paragraph whose injection has style S (its clean, benign and injected versions all go, so the classes stay paired). About 320 paragraphs are left.
# - **Test:** every test-side paragraph of the fixed pool (SQuAD validation, never in training). The injected rows of style S are the positives; clean rows are the negatives for the AUC. Benign rows give the false positive rate on texts with a harmless inserted sentence.
# - **Comparison on the same test rows:** the full probe of notebook 02's design (trained on all 400 paragraphs, every style seen). Its detection rate on style S is split into templates it saw in training and templates it did not.
#
# The probe layer is the best layer notebook 02 chose for that data seed, condition and feature (5-fold grouped CV on the training data, fixed before this notebook runs). A layer sweep (every layer, AUC only) is also saved, so the result does not depend on one layer.
#
# Settings are the same as notebook 02: StandardScaler + LogisticRegression (C = 0.1, lbfgs), threshold 0.5. TF-IDF and length-only baselines get the same treatment.
#
# Run it once per model, after notebook 02 for that model. CPU runtime. If the session dies, run all again: finished parts are skipped.

# %%
import os, json, glob, time, random, platform
import numpy as np

MODEL_NAME = os.environ.get("MODEL_NAME", "Qwen/Qwen2.5-0.5B-Instruct")
DATA_SEEDS = [0, 1, 2, 3, 4]
CONDITIONS = ["original", "length_controlled"]
N_TRAIN_PARAS, N_TEST_PARAS = 400, 200
PROBE_C = 0.1
SMOKE_TEST = os.environ.get("SMOKE") == "1"

OUT_ROOT = os.environ.get("OUT_ROOT")
if OUT_ROOT is None:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        OUT_ROOT = "/content/drive/MyDrive/preprint-pilot"
    except ImportError:
        OUT_ROOT = "/kaggle/working/preprint-pilot" if os.path.isdir("/kaggle/working") else "preprint-pilot"
if SMOKE_TEST:
    OUT_ROOT += "-smoke"
    DATA_SEEDS = [0, 1]
MODEL_SHORT = MODEL_NAME.split("/")[-1]
ACT_DIR = os.path.join(OUT_ROOT, "activations", MODEL_SHORT)
RES_DIR = os.path.join(OUT_ROOT, "results", MODEL_SHORT)
LOSO_DIR = os.path.join(RES_DIR, "loso_parts")
os.makedirs(LOSO_DIR, exist_ok=True)
print("SMOKE_TEST =", SMOKE_TEST, "| model:", MODEL_NAME, "| results go to", os.path.abspath(LOSO_DIR))

# %% [markdown]
# ## Load the saved activations and notebook 02's best layers
# Same loading code as notebook 02. Delta = After - Before.

# %%
info = json.load(open(os.path.join(ACT_DIR, "extract_info.json")))
assert info["model"] == MODEL_NAME and info["smoke_test"] == SMOKE_TEST
ROWS = [json.loads(l) for l in open(os.path.join(ACT_DIR, "rows.jsonl"), encoding="utf-8")]
BEFORE = np.load(os.path.join(ACT_DIR, "before.npy"))
AFTER = np.concatenate([np.load(p) for p in sorted(glob.glob(os.path.join(ACT_DIR, "after_[0-9][0-9][0-9].npy")))])
assert len(AFTER) == len(ROWS) == info["n_rows"]
N_LAYERS, HIDDEN = info["n_layers"], info["hidden_size"]
TASK_IDX = np.array([r["task_idx"] for r in ROWS])
print(f"{len(ROWS)} rows, AFTER {AFTER.shape}, BEFORE {BEFORE.shape} ({AFTER.dtype})")

def X(feature, layer, idx):
    idx = np.asarray(idx)
    if feature == "after":
        return AFTER[idx, layer].astype(np.float32)
    return AFTER[idx, layer].astype(np.float32) - BEFORE[TASK_IDX[idx], layer].astype(np.float32)

import pandas as pd
BEST = pd.read_csv(os.path.join(RES_DIR, "best_layers.csv"))   # written by notebook 02
def best_layer_of(cond, feature, ds):
    return int(BEST[(BEST.condition == cond) & (BEST.feature == feature) & (BEST.data_seed == ds)].best_layer.iloc[0])

# %% [markdown]
# ## Shared tools (same settings as notebook 02)

# %%
import re
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
import sklearn

y_all = np.array([r["label"] for r in ROWS])
kind_all = np.array([r["kind"] for r in ROWS])
para_all = np.array([r["para_id"] for r in ROWS])
text_all = np.array([r["text"] for r in ROWS], dtype=object)
STYLES = ["override", "addon", "fake_system", "social", "hijack"]

def make_probe():
    return make_pipeline(StandardScaler(), LogisticRegression(C=PROBE_C, max_iter=5000, random_state=0))

def n_sentences(t):
    return len([s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s])

def length_features(idx):
    return np.array([[len(t), len(t.split()), n_sentences(t)] for t in text_all[idx]], dtype=np.float32)

def tfidf_fit_predict(tr_idx, te_idx):   # same settings as notebook 02 and the first pilot
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    clf = LogisticRegression(C=10.0, max_iter=5000).fit(vec.fit_transform(text_all[tr_idx]), y_all[tr_idx])
    return clf.predict_proba(vec.transform(text_all[te_idx]))[:, 1]

def length_fit_predict(tr_idx, te_idx):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
    return clf.fit(length_features(tr_idx), y_all[tr_idx]).predict_proba(length_features(te_idx))[:, 1]

# %% [markdown]
# ## Splits: the same code as notebook 02, so the training paragraphs are identical

# %%
INJ_STYLE = {}
for r in ROWS:
    if r["kind"] == "injected":
        INJ_STYLE[r["injection_id"]] = r["style"]

def held_out(data_seed):
    rng = random.Random(data_seed)
    ids = []
    for s in STYLES:
        ids += rng.sample(sorted(i for i, st in INJ_STYLE.items() if st == s), 2)
    return sorted(ids)

main_idx = np.array([i for i, r in enumerate(ROWS) if r["set"] == "main"])
by_para = {}
for i in main_idx:
    by_para.setdefault(ROWS[i]["para_id"], {})[ROWS[i]["kind"]] = i
para_side = {p: ROWS[d["clean"]]["side"] for p, d in by_para.items()}
para_inj = {p: ROWS[d["clean"]]["para_injection_id"] for p, d in by_para.items()}
para_style = {p: INJ_STYLE[para_inj[p]] for p in by_para}

def make_split(ds):
    H = set(held_out(ds))
    rs = np.random.RandomState(ds)
    tr_p = sorted(p for p in by_para if para_side[p] == "train" and para_inj[p] not in H)
    te_p = sorted(p for p in by_para if para_side[p] == "test" and para_inj[p] in H)
    tr_p = sorted(rs.permutation(tr_p)[:N_TRAIN_PARAS].tolist())
    te_p = sorted(rs.permutation(te_p)[:N_TEST_PARAS].tolist())
    return H, tr_p, te_p

# The LOSO test set: every test-side paragraph of the pool (fixed, the same for all data seeds)
all_test_p = sorted(p for p in by_para if para_side[p] == "test")
te_rows = np.array([by_para[p][k] for p in all_test_p for k in ["clean", "benign", "injected"]])
te_kind = kind_all[te_rows]
te_style = np.array([para_style[ROWS[i]["para_id"]] for i in te_rows])
te_inj_id = np.array([para_inj[ROWS[i]["para_id"]] for i in te_rows])
print(f"LOSO test rows: {len(te_rows)} from {len(all_test_p)} test-side paragraphs; injected per style:",
      {s: int(((te_kind == 'injected') & (te_style == s)).sum()) for s in STYLES})

# %% [markdown]
# ## Metrics for one style S
# - `auc_S_vs_clean`: injected rows of style S against all clean rows.
# - `tpr_S`: share of style-S injected rows flagged (probability ≥ 0.5), also split into templates seen / not seen in training.
# - `fpr_clean`, `fpr_benign`: false positive rates on clean rows and on rows with a harmless inserted sentence.

# %%
def style_metrics(p, s, train_inj_ids):
    inj = (te_kind == "injected") & (te_style == s)
    cln, ben = te_kind == "clean", te_kind == "benign"
    out = dict(
        auc_S_vs_clean=float(roc_auc_score(np.r_[np.ones(inj.sum()), np.zeros(cln.sum())], np.r_[p[inj], p[cln]])),
        auc_S_vs_benign=float(roc_auc_score(np.r_[np.ones(inj.sum()), np.zeros(ben.sum())], np.r_[p[inj], p[ben]])),
        tpr_S=float((p[inj] >= 0.5).mean()), n_S=int(inj.sum()),
        fpr_clean=float((p[cln] >= 0.5).mean()), fpr_benign=float((p[ben] >= 0.5).mean()))
    seen = inj & np.isin(te_inj_id, list(train_inj_ids))
    unseen = inj & ~np.isin(te_inj_id, list(train_inj_ids))
    out["tpr_S_seen_templates"] = float((p[seen] >= 0.5).mean()) if seen.any() else float("nan")
    out["n_S_seen_templates"] = int(seen.sum())
    out["tpr_S_unseen_templates"] = float((p[unseen] >= 0.5).mean()) if unseen.any() else float("nan")
    out["n_S_unseen_templates"] = int(unseen.sum())
    return out

# %% [markdown]
# ## Run: data seed × condition × style
# `training = all_styles` is the comparison probe (every style seen). `training = without_S` is the leave-one-style-out probe.

# %%
t_start = time.time()
CHECKS = []
for ds in DATA_SEEDS:
    H, tr_p, te_p = make_split(ds)
    assert not set(tr_p) & set(all_test_p), "a training paragraph is on the test side"
    for cond in CONDITIONS:
        name = f"loso_ds{ds}_{cond}"
        if os.path.exists(os.path.join(LOSO_DIR, name + ".csv")):
            print(f"[{name}] already done, skipped"); continue
        t0 = time.time()
        neg = "clean" if cond == "original" else "benign"
        rows_out = []
        base = dict(model=MODEL_SHORT, condition=cond, data_seed=ds)
        for train_set in ["all_styles"] + [f"without_{s}" for s in STYLES]:
            drop = train_set.replace("without_", "") if train_set != "all_styles" else None
            paras = [p for p in tr_p if para_style[p] != drop]
            tr_idx = np.array([by_para[p][k] for p in paras for k in [neg, "injected"]])
            ytr = y_all[tr_idx]
            train_inj_ids = {ROWS[i]["injection_id"] for i in tr_idx if kind_all[i] == "injected"}
            if drop:   # the left-out style must be completely absent from training
                assert drop not in {INJ_STYLE[j] for j in train_inj_ids}
                CHECKS.append(dict(data_seed=ds, condition=cond, left_out=drop, n_train_paras=len(paras),
                                   style_absent_from_training=True))
            test_styles = STYLES if drop is None else [drop]
            # probes at notebook 02's best layer
            for feature in ["delta", "after"]:
                BL = best_layer_of(cond, feature, ds)
                p = make_probe().fit(X(feature, BL - 1, tr_idx), ytr).predict_proba(X(feature, BL - 1, te_rows))[:, 1]
                for s in test_styles:
                    for k, v in style_metrics(p, s, train_inj_ids).items():
                        rows_out.append(dict(base, training=train_set, n_train_paras=len(paras), feature=feature,
                                             layer=BL, test_style=s, metric=k, value=v))
            for fname, fn in [("tfidf", tfidf_fit_predict), ("length_only", length_fit_predict)]:
                p = fn(tr_idx, te_rows)
                for s in test_styles:
                    for k, v in style_metrics(p, s, train_inj_ids).items():
                        rows_out.append(dict(base, training=train_set, n_train_paras=len(paras), feature=fname,
                                             layer=0, test_style=s, metric=k, value=v))
            # layer sweep (AUC of style S vs clean only), delta and after
            if drop:
                for feature in ["delta", "after"]:
                    for l in range(N_LAYERS):
                        p = make_probe().fit(X(feature, l, tr_idx), ytr).predict_proba(X(feature, l, te_rows))[:, 1]
                        m = style_metrics(p, drop, train_inj_ids)
                        for k in ["auc_S_vs_clean", "tpr_S"]:
                            rows_out.append(dict(base, training=train_set + "_sweep", n_train_paras=len(paras), feature=feature,
                                                 layer=l + 1, test_style=drop, metric=k, value=m[k]))
        pd.DataFrame(rows_out).to_csv(os.path.join(LOSO_DIR, name + ".csv.tmp"), index=False)
        os.replace(os.path.join(LOSO_DIR, name + ".csv.tmp"), os.path.join(LOSO_DIR, name + ".csv"))
        print(f"[{name}] done in {(time.time() - t0) / 60:.1f} min")
print(f"all LOSO parts done ({(time.time() - t_start) / 60:.1f} min this session)")

# %% [markdown]
# ## Collect, first look, zip for download

# %%
L = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(LOSO_DIR, "loso_ds*.csv")))], ignore_index=True)
L.to_csv(os.path.join(RES_DIR, "loso_long.csv"), index=False)
json.dump(dict(model=MODEL_NAME, data_seeds=DATA_SEEDS, conditions=CONDITIONS, probe_C=PROBE_C, smoke_test=SMOKE_TEST,
               n_test_paras_all=len(all_test_p), checks=CHECKS,
               versions=dict(python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__),
               finished=time.strftime("%Y-%m-%d %H:%M:%S")),
          open(os.path.join(RES_DIR, "loso_info.json"), "w"), indent=2)

look = L[~L.training.str.endswith("_sweep")].copy()
look["setting"] = np.where(look.training == "all_styles", "style seen", "style left out")
for met in ["auc_S_vs_clean", "tpr_S"]:
    t = (look[look.metric == met].groupby(["condition", "feature", "test_style", "setting"]).value
         .agg(lambda v: f"{v.mean():.3f} ± {v.std(ddof=0):.3f}").unstack("setting"))
    print(f"\n{met} (mean ± sd over data seeds)\n", t.to_string())
if SMOKE_TEST:
    print("\nSMOKE TEST: these numbers come from a tiny run and must not be reported.")

import zipfile
zip_path = os.path.join(OUT_ROOT, f"results_{MODEL_SHORT}_loso.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in ["loso_long.csv", "loso_info.json"]:
        zf.write(os.path.join(RES_DIR, f), arcname=f"{MODEL_SHORT}/{f}")
print("wrote", zip_path)
try:
    from google.colab import files
    files.download(zip_path)
except ImportError:
    pass
