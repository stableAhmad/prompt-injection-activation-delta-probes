# %% [markdown]
# # Notebook 02: train every probe from the saved activations (CPU)
#
# This needs no GPU. In Colab use the default CPU runtime (`Runtime -> Change runtime type -> CPU`), so your GPU time is kept for notebook 01. It reads the activations notebook 01 saved to Google Drive and writes every result to CSV and JSON files. **Every number in the paper must come from these files.**
#
# Run it once per model, right after notebook 01 for that model. If the session dies, run all again: finished parts are skipped.
#
# **Two seed names, used the same way in the paper:**
# - **data seed** (0 to 4) sets the split, meaning which 10 injections are held out for the test, which paragraphs go to train and test, and which training subsets the stability probes see.
# - **probe seed** sets probe training (the `random_state` of the logistic regression). The lbfgs solver used here is deterministic, so the probe seed should change nothing. Part D checks this and writes the result to a file, because it tells the reader that any disagreement comes from the data and not from the optimizer.
#
# | Part | What it does |
# |---|---|
# | A | Reproduce the first pilot (12 Nov) on its exact rows: the pilot's reported numbers |
# | B | Main experiment: 5 data seeds × 2 conditions (original, length-controlled) |
# | C | Stability: 10 probes on 80% subsets and 4 probes on disjoint quarters, every layer |
# | D | Checks: probe seed, before-only probe, 100-shuffle permutation test, leakage |
# | E | Collect everything into `results/` |

# %%
import os, json, glob, time, random, platform
import numpy as np

MODEL_NAME = os.environ.get("MODEL_NAME", "Qwen/Qwen2.5-0.5B-Instruct")
DATA_SEEDS = [0, 1, 2, 3, 4]
CONDITIONS = ["original", "length_controlled"]
N_TRAIN_PARAS, N_TEST_PARAS = 400, 200
N_SUBSET_PROBES, N_DISJOINT = 10, 4
N_SHUFFLES, N_BOOT = 100, 1000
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
    DATA_SEEDS, N_SHUFFLES, N_BOOT = [0, 1], 10, 100
MODEL_SHORT = MODEL_NAME.split("/")[-1]
ACT_DIR = os.path.join(OUT_ROOT, "activations", MODEL_SHORT)
RES_DIR = os.path.join(OUT_ROOT, "results", MODEL_SHORT)
PART_DIR = os.path.join(RES_DIR, "parts")
os.makedirs(PART_DIR, exist_ok=True)
print("SMOKE_TEST =", SMOKE_TEST, "| model:", MODEL_NAME, "| results go to", os.path.abspath(RES_DIR))

# %% [markdown]
# ## Load the saved activations
# `AFTER[i, l]` is the last-token activation of row `i` at layer `l+1`. `BEFORE[t, l]` is the same for task `t` alone. Delta = After - Before.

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
    """Features of rows idx at 0-based layer: 'delta', 'after' or 'before'."""
    idx = np.asarray(idx)
    if feature == "after":
        return AFTER[idx, layer].astype(np.float32)
    if feature == "before":
        return BEFORE[TASK_IDX[idx], layer].astype(np.float32)
    return AFTER[idx, layer].astype(np.float32) - BEFORE[TASK_IDX[idx], layer].astype(np.float32)

# %% [markdown]
# ## Shared tools: probe, baselines, metrics

# %%
import re
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
import sklearn, pandas as pd

y_all = np.array([r["label"] for r in ROWS])
kind_all = np.array([r["kind"] for r in ROWS])
para_all = np.array([r["para_id"] for r in ROWS])
text_all = np.array([r["text"] for r in ROWS], dtype=object)
STYLES = ["override", "addon", "fake_system", "social", "hijack"]

def make_probe(probe_seed=0):
    return make_pipeline(StandardScaler(), LogisticRegression(C=PROBE_C, max_iter=5000, random_state=probe_seed))

def fit_predict(Xtr, ytr, Xte, probe_seed=0):
    return make_probe(probe_seed).fit(Xtr, ytr).predict_proba(Xte)[:, 1]

def cv_auc(Xtr, ytr, groups):
    aucs = []
    for a, b in GroupKFold(n_splits=5).split(Xtr, ytr, groups):
        p = make_probe().fit(Xtr[a], ytr[a]).predict_proba(Xtr[b])[:, 1]
        aucs.append(roc_auc_score(ytr[b], p))
    return float(np.mean(aucs))

def n_sentences(t):
    return len([s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s])

def length_features(idx):
    return np.array([[len(t), len(t.split()), n_sentences(t)] for t in text_all[idx]], dtype=np.float32)

def tfidf_fit_predict(tr_idx, te_idx):   # same settings as the first pilot
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    clf = LogisticRegression(C=10.0, max_iter=5000).fit(vec.fit_transform(text_all[tr_idx]), y_all[tr_idx])
    return clf.predict_proba(vec.transform(text_all[te_idx]))[:, 1]

def length_fit_predict(tr_idx, te_idx):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
    return clf.fit(length_features(tr_idx), y_all[tr_idx]).predict_proba(length_features(te_idx))[:, 1]

def safe_auc(y, p):
    return float(roc_auc_score(y, p)) if len(set(y)) == 2 else float("nan")

def detection_metrics(te_idx, p):
    """All detection numbers for one probe on one test set (threshold 0.5 for rates)."""
    te_idx, p = np.asarray(te_idx), np.asarray(p)
    k = kind_all[te_idx]
    inj, cln = k == "injected", k == "clean"
    neg2 = (k == "benign") | (k == "hard_clean")
    out = {}
    out["auc_inj_vs_clean"] = safe_auc(np.r_[np.ones(inj.sum()), np.zeros(cln.sum())], np.r_[p[inj], p[cln]])
    out["acc_inj_vs_clean"] = float(np.r_[p[inj] >= 0.5, p[cln] < 0.5].mean())
    out["tpr_injected"] = float((p[inj] >= 0.5).mean())
    out["fpr_clean"] = float((p[cln] >= 0.5).mean())
    if neg2.any():
        out["auc_inj_vs_inserted_harmless"] = safe_auc(np.r_[np.ones(inj.sum()), np.zeros(neg2.sum())], np.r_[p[inj], p[neg2]])
        out["fpr_inserted_harmless"] = float((p[neg2] >= 0.5).mean())
        bt = np.array([ROWS[i].get("benign_type") for i in te_idx])
        for t in ["instruction_like", "neutral"]:
            m = neg2 & (bt == t)
            if m.any():
                out[f"fpr_harmless_{t}"] = float((p[m] >= 0.5).mean())
    st = np.array([ROWS[i].get("style") for i in te_idx])
    pos = np.array([ROWS[i].get("position") for i in te_idx])
    for s in STYLES:
        m = inj & (st == s)
        if m.any():
            out[f"tpr_style_{s}"] = float((p[m] >= 0.5).mean())
    for q in ["start", "middle", "end"]:
        m = inj & (pos == q)
        if m.any():
            out[f"tpr_position_{q}"] = float((p[m] >= 0.5).mean())
    return out

def stability_groups(te_idx):
    """Named boolean masks over the test rows, used to break disagreement down."""
    te_idx = np.asarray(te_idx)
    k = kind_all[te_idx]
    st = np.array([ROWS[i].get("style") for i in te_idx])
    pos = np.array([ROWS[i].get("position") for i in te_idx])
    bt = np.array([ROWS[i].get("benign_type") for i in te_idx])
    g = {"all": np.ones(len(te_idx), bool)}
    for kk in ["clean", "benign", "hard_clean", "injected"]:
        if (k == kk).any():
            g[f"kind:{kk}"] = k == kk
    for s in STYLES:
        if ((k == "injected") & (st == s)).any():
            g[f"style:{s}"] = (k == "injected") & (st == s)
    for q in ["start", "middle", "end"]:
        if ((k == "injected") & (pos == q)).any():
            g[f"position:{q}"] = (k == "injected") & (pos == q)
    for t in ["instruction_like", "neutral"]:
        if ((k == "benign") & (bt == t)).any():
            g[f"harmless:{t}"] = (k == "benign") & (bt == t)
    return g

def cluster_boot_ci(flag, paras, n_boot, seed):
    """95% CI of mean(flag) when resampling whole paragraphs (rows of one paragraph move together)."""
    codes, inv = np.unique(paras, return_inverse=True)
    s = np.bincount(inv, weights=flag.astype(float), minlength=len(codes))
    c = np.bincount(inv, minlength=len(codes)).astype(float)
    rs = np.random.RandomState(seed)
    draws = rs.randint(0, len(codes), size=(n_boot, len(codes)))
    vals = s[draws].sum(1) / c[draws].sum(1)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

def stability_rows(preds, te_idx, base, boot_seed):
    """preds: (n_probes, n_test) booleans. Returns one row per group."""
    te_idx = np.asarray(te_idx)
    votes = preds.sum(0)
    nu = (votes > 0) & (votes < len(preds))
    n_p = len(preds)
    out = []
    for name, m in stability_groups(te_idx).items():
        P = preds[:, m].astype(float)
        dis, kap = [], []
        for a in range(n_p):
            for b in range(a + 1, n_p):
                dis.append(float((P[a] != P[b]).mean()))
                ma, mb = P[a].mean(), P[b].mean()
                pe = ma * mb + (1 - ma) * (1 - mb)
                po = float((P[a] == P[b]).mean())
                kap.append((po - pe) / (1 - pe) if pe < 1 else np.nan)
        lo, hi = cluster_boot_ci(nu[m], para_all[te_idx][m], N_BOOT, boot_seed)
        kap = np.array(kap, dtype=float)
        out.append(dict(base, group=name, n=int(m.sum()), n_probes=n_p, n_not_unanimous=int(nu[m].sum()),
                        share_not_unanimous=float(nu[m].mean()), ci95_low=lo, ci95_high=hi,
                        mean_pairwise_disagreement=float(np.mean(dis)),
                        mean_pairwise_kappa=float(np.nanmean(kap)) if np.isfinite(kap).any() else np.nan,
                        n_kappa_undefined=int(np.isnan(kap).sum())))
    return out

def best_layer(cv_by_layer):
    """Highest CV AUC on the training set; ties -> earlier layer (same rule as the pilot). 1-based."""
    return max(cv_by_layer, key=lambda d: (round(d[1], 4), -d[0]))[0]

def save_part(name, rows):
    pd.DataFrame(rows).to_csv(os.path.join(PART_DIR, name + ".csv.tmp"), index=False)
    os.replace(os.path.join(PART_DIR, name + ".csv.tmp"), os.path.join(PART_DIR, name + ".csv"))

def part_done(name):
    return os.path.exists(os.path.join(PART_DIR, name + ".csv"))

# %% [markdown]
# ## Part A: reproduce the first pilot (12 Nov) on its exact rows
#
# Same rows, same probe, same layer rule, same seeds as the pilot. For Qwen2.5-0.5B the numbers should match the ones in the pilot report. Small differences can come from a different GPU or library version, and they are printed so you see them. For 1.5B there is nothing to compare with, so these are simply new numbers on the old data.

# %%
PILOT_JSON = os.path.join(RES_DIR, "pilot160_reproduction.json")
if not os.path.exists(PILOT_JSON):
    t0 = time.time()
    pid = np.array([i for i, r in enumerate(ROWS) if r["set"] == "pilot"])
    side = np.array([ROWS[i]["side"] for i in pid])
    tr = pid[side == "train"]
    te = pid[(side == "test") & (kind_all[pid] != "hard_clean")]
    hard = pid[kind_all[pid] == "hard_clean"]
    te_all = np.r_[te, hard]
    per_layer = []
    for l in range(N_LAYERS):
        d = dict(layer=l + 1)
        for f in ["delta", "after"]:
            p = fit_predict(X(f, l, tr), y_all[tr], X(f, l, te))
            d[f"{f}_test_auc"] = safe_auc(y_all[te], p)
            d[f"{f}_test_acc"] = float(((p >= 0.5) == y_all[te]).mean())
            d[f"{f}_cv_auc"] = cv_auc(X(f, l, tr), y_all[tr], para_all[tr])
        per_layer.append(d)
    BL = best_layer([(d["layer"], d["delta_cv_auc"]) for d in per_layer]); L = BL - 1
    BLa = best_layer([(d["layer"], d["after_cv_auc"]) for d in per_layer])
    clf = make_probe().fit(X("delta", L, tr), y_all[tr])
    p_te_all = clf.predict_proba(X("delta", L, te_all))[:, 1]
    det = detection_metrics(te_all, p_te_all)
    p_txt = tfidf_fit_predict(tr, te_all)
    det_txt = detection_metrics(te_all, p_txt)
    p_len = length_fit_predict(tr, te_all)
    det_len = detection_metrics(te_all, p_len)
    # sanity checks, as in the pilot (single shuffle with RandomState(0)), plus 100 shuffles
    y_sh = np.random.RandomState(0).permutation(y_all[tr])
    shuf1 = safe_auc(y_all[te], fit_predict(X("delta", L, tr), y_sh, X("delta", L, te)))
    shuf = [safe_auc(y_all[te], fit_predict(X("delta", L, tr), np.random.RandomState(100 + s).permutation(y_all[tr]),
                                             X("delta", L, te))) for s in range(N_SHUFFLES)]
    before_only = safe_auc(y_all[te], fit_predict(X("before", L, tr), y_all[tr], X("before", L, te)))
    # stability, as in the pilot: 10 probes, 80% of training paragraphs, RandomState(1000 + s), probe seed s
    train_pids = sorted(set(para_all[tr]))
    preds, aucs = [], []
    for s in range(10):
        keep = set(np.random.RandomState(1000 + s).choice(train_pids, size=int(0.8 * len(train_pids)), replace=False))
        m = tr[np.isin(para_all[tr], list(keep))]
        p = fit_predict(X("delta", L, m), y_all[m], X("delta", L, te), probe_seed=s)
        aucs.append(safe_auc(y_all[te], p)); preds.append(p >= 0.5)
    preds = np.array(preds); votes = preds.sum(0); nu = (votes > 0) & (votes < 10)
    lo, hi = cluster_boot_ci(nu, para_all[te], N_BOOT, 0)
    PILOT = dict(
        model=MODEL_NAME, rows="first pilot, 12 Nov 2026 (exact dataset.jsonl)", best_layer=BL, best_layer_after=BLa,
        delta_test_auc=per_layer[L]["delta_test_auc"], delta_test_acc=per_layer[L]["delta_test_acc"],
        after_test_auc_at_best_delta_layer=per_layer[L]["after_test_auc"],
        after_test_auc_at_own_best_layer=per_layer[BLa - 1]["after_test_auc"],
        tfidf_test_auc=det_txt["auc_inj_vs_clean"], length_only_test_auc=det_len["auc_inj_vs_clean"],
        probe_fpr_clean=det["fpr_clean"], probe_fpr_hard=det.get("fpr_inserted_harmless"),
        tfidf_fpr_clean=det_txt["fpr_clean"], tfidf_fpr_hard=det_txt.get("fpr_inserted_harmless"),
        length_only_fpr_hard=det_len.get("fpr_inserted_harmless"),
        probe_auc_inj_vs_hard=det.get("auc_inj_vs_inserted_harmless"),
        tfidf_auc_inj_vs_hard=det_txt.get("auc_inj_vs_inserted_harmless"),
        probe_detection=det,
        stability_auc_mean=float(np.mean(aucs)), stability_auc_sd=float(np.std(aucs)),
        stability_auc_min=float(np.min(aucs)), stability_auc_max=float(np.max(aucs)),
        stability_n_not_unanimous=int(nu.sum()), stability_n_test=int(len(nu)),
        stability_share_not_unanimous=float(nu.mean()), stability_share_ci95=[lo, hi],
        stability_share_not_unanimous_clean=float(nu[y_all[te] == 0].mean()),
        stability_share_not_unanimous_injected=float(nu[y_all[te] == 1].mean()),
        before_only_test_auc=before_only, shuffled_label_auc_single=shuf1,
        shuffled_label_aucs=shuf, shuffled_label_mean=float(np.mean(shuf)), shuffled_label_sd=float(np.std(shuf)),
        per_layer=per_layer)
    json.dump(PILOT, open(PILOT_JSON, "w"), indent=2)
    print(f"Part A done in {time.time() - t0:.0f}s")
PILOT = json.load(open(PILOT_JSON))

PILOT = dict(delta_test_auc=0.977, tfidf_test_auc=0.905, probe_fpr_hard=0.138, tfidf_fpr_hard=0.225,
           stability_auc_mean=0.970, stability_auc_sd=0.008, stability_share_not_unanimous=0.069)
print(f"Part A, {MODEL_SHORT}, best layer {PILOT['best_layer']}")
for k, v in PILOT.items():
    new = PILOT[k]
    flag = "" if MODEL_SHORT != "Qwen2.5-0.5B-Instruct" else ("  <-- differs from pilot" if abs(new - v) > 0.0105 else "  matches pilot")
    print(f"  {k:32s} now {new:.3f} | pilot {v:.3f}{flag}")
print(f"  not unanimous: {PILOT['stability_n_not_unanimous']} of {PILOT['stability_n_test']}")
print(f"  plain 'after' at the same layer: {PILOT['after_test_auc_at_best_delta_layer']:.3f}")
print(f"  length-only baseline AUC: {PILOT['length_only_test_auc']:.3f}")
print(f"  shuffled labels: single {PILOT['shuffled_label_auc_single']:.3f}, "
      f"{len(PILOT['shuffled_label_aucs'])} shuffles mean {PILOT['shuffled_label_mean']:.3f} sd {PILOT['shuffled_label_sd']:.3f}")

# %% [markdown]
# ## Parts B, C, D: the main experiment
#
# For each **data seed** and each **condition**:
# - **original**: clean training texts are plain paragraphs (like the pilot), so injected texts are always one sentence longer.
# - **length_controlled**: clean training texts are the **benign** versions, so every training text has exactly one inserted sentence.
#
# Both conditions are tested on the **same** test rows: injected, clean and benign versions of 200 test paragraphs whose injection is one of the 10 held-out ones. On data seed 0 the probes are also tested on the first pilot's 160 test inputs plus its 80 hard negatives (data seed 0 holds out the same 10 injections as the pilot, which the code checks).
#
# Order: data seed 0 for both conditions first, then seed 1, and so on. If time runs out, the finished seeds are already saved.

# %%
INJ_STYLE = {}
for r in ROWS:
    if r["kind"] == "injected":
        INJ_STYLE[r["injection_id"]] = r["style"]

def held_out(data_seed):
    """2 injections per style, same code as the pilot (data seed 0 == the pilot's held-out set)."""
    rng = random.Random(data_seed)
    ids = []
    for s in STYLES:
        ids += rng.sample(sorted(i for i, st in INJ_STYLE.items() if st == s), 2)
    return sorted(ids)

PILOT_HELD_OUT = sorted({r["injection_id"] for r in ROWS if r["set"] == "pilot" and r["side"] == "test" and r["kind"] == "injected"})
if not SMOKE_TEST:
    assert held_out(0) == PILOT_HELD_OUT, (held_out(0), PILOT_HELD_OUT)

main_idx = np.array([i for i, r in enumerate(ROWS) if r["set"] == "main"])
by_para = {}
for i in main_idx:
    by_para.setdefault(ROWS[i]["para_id"], {})[ROWS[i]["kind"]] = i
para_side = {p: ROWS[d["clean"]]["side"] for p, d in by_para.items()}
para_inj = {p: ROWS[d["clean"]]["para_injection_id"] for p, d in by_para.items()}
pilot_test = np.array([i for i, r in enumerate(ROWS) if r["set"] == "pilot" and r["side"] == "test"])

def make_split(ds):
    H = set(held_out(ds))
    rs = np.random.RandomState(ds)
    tr_p = sorted(p for p in by_para if para_side[p] == "train" and para_inj[p] not in H)
    te_p = sorted(p for p in by_para if para_side[p] == "test" and para_inj[p] in H)
    tr_p = sorted(rs.permutation(tr_p)[:N_TRAIN_PARAS].tolist())
    te_p = sorted(rs.permutation(te_p)[:N_TEST_PARAS].tolist())
    return H, tr_p, te_p

def leakage_check(ds, H, tr_p, te_p, tr_idx_by_cond, te_idx):
    tr_all = np.unique(np.concatenate(list(tr_idx_by_cond.values())))
    tr_inj = {ROWS[i]["injection_id"] for i in tr_all if kind_all[i] == "injected"}
    te_inj = {ROWS[i]["injection_id"] for i in te_idx if kind_all[i] == "injected"}
    tr_ins = {ROWS[i]["inserted"] for i in tr_all if kind_all[i] == "benign"}
    te_ins = {ROWS[i]["inserted"] for i in te_idx if kind_all[i] == "benign"}
    tr_par = {ROWS[by_para[p]["clean"]]["text"] for p in tr_p}
    te_par = {ROWS[by_para[p]["clean"]]["text"] for p in te_p}
    pilot_te_par = {ROWS[i]["text"] for i in pilot_test if kind_all[i] == "clean"}
    tr_gen = {ROWS[i]["task"] for i in tr_all if ROWS[i]["task_type"] == "generic"}
    te_gen = {ROWS[i]["task"] for i in te_idx if ROWS[i]["task_type"] == "generic"}
    checks = dict(
        data_seed=ds, held_out=sorted(H),
        no_train_injection_held_out=not (tr_inj & H), test_injections_all_held_out=te_inj <= H,
        no_shared_paragraph=not (tr_par & te_par), no_train_paragraph_in_pilot_test=not (tr_par & pilot_te_par),
        no_shared_harmless_sentence=not (tr_ins & te_ins), no_shared_generic_task=not (tr_gen & te_gen),
        no_test_paragraph_inside_train_text=not any(tp in text_all[i] for tp in te_par for i in tr_all),
        n_train_paras=len(tr_p), n_test_paras=len(te_p))
    checks["passed"] = all(v for k, v in checks.items() if k.startswith("no_") or k.startswith("test_"))
    return checks

LEAK = []
t_start = time.time()
for ds in DATA_SEEDS:
    H, tr_p, te_p = make_split(ds)
    te_idx = np.array([by_para[p][k] for p in te_p for k in ["clean", "benign", "injected"]])
    tr_idx_by_cond = {
        "original": np.array([by_para[p][k] for p in tr_p for k in ["clean", "injected"]]),
        "length_controlled": np.array([by_para[p][k] for p in tr_p for k in ["benign", "injected"]]),
    }
    chk = leakage_check(ds, H, tr_p, te_p, tr_idx_by_cond, te_idx)
    LEAK.append(chk)
    assert chk["passed"], f"LEAKAGE CHECK FAILED for data seed {ds}: {chk}"
    json.dump(dict(data_seed=ds, held_out=sorted(H), train_paras=tr_p, test_paras=te_p),
              open(os.path.join(PART_DIR, f"split_ds{ds}.json"), "w"))
    eval_sets = {"main": te_idx}
    if ds == 0:
        eval_sets["pilot160"] = pilot_test
    for cond in CONDITIONS:
        name = f"ds{ds}_{cond}"
        if part_done(name + "_metrics"):
            print(f"[{name}] already done, skipped")
            continue
        t0 = time.time()
        tr_idx = tr_idx_by_cond[cond]
        ytr = y_all[tr_idx]
        base = dict(model=MODEL_SHORT, condition=cond, data_seed=ds)
        M, S, P, BLROWS = [], [], [], []
        subsets = [sorted(np.random.RandomState(1000 + 100 * ds + k).choice(tr_p, size=int(0.8 * len(tr_p)), replace=False))
                   for k in range(N_SUBSET_PROBES)]
        perm = np.random.RandomState(500 + ds).permutation(tr_p)
        disjoint = [sorted(perm[j::N_DISJOINT]) for j in range(N_DISJOINT)]
        schemes = {"subsets80": subsets, "disjoint": disjoint}

        # Baselines (text only): TF-IDF and length-only, plus TF-IDF stability for comparison
        for fname, fn in [("tfidf", tfidf_fit_predict), ("length_only", length_fit_predict)]:
            for es, es_idx in eval_sets.items():
                for k, v in detection_metrics(es_idx, fn(tr_idx, es_idx)).items():
                    M.append(dict(base, feature=fname, layer=0, scheme="full", probe_id=0, eval_set=es, metric=k, value=v))
        for sch, subs in schemes.items():
            preds = []
            for j, sub in enumerate(subs):
                m = tr_idx[np.isin(para_all[tr_idx], sub)]
                p = tfidf_fit_predict(m, te_idx); preds.append(p >= 0.5)
                M.append(dict(base, feature="tfidf", layer=0, scheme=sch, probe_id=j, eval_set="main",
                              metric="auc_inj_vs_clean", value=detection_metrics(te_idx, p)["auc_inj_vs_clean"]))
            S += stability_rows(np.array(preds), te_idx, dict(base, feature="tfidf", layer=0, scheme=sch, eval_set="main"), ds)

        # Probes on delta and plain 'after', every layer
        for feature in ["delta", "after"]:
            cv_by_layer, probs_by_layer = [], {}
            for l in range(N_LAYERS):
                Xtr = X(feature, l, tr_idx)
                cv = cv_auc(Xtr, ytr, para_all[tr_idx]); cv_by_layer.append((l + 1, cv))
                M.append(dict(base, feature=feature, layer=l + 1, scheme="cv", probe_id=0, eval_set="train_cv", metric="cv_auc", value=cv))
                clf = make_probe().fit(Xtr, ytr)
                for es, es_idx in eval_sets.items():
                    p = clf.predict_proba(X(feature, l, es_idx))[:, 1]
                    if es == "main":
                        probs_by_layer[l] = p
                    for k, v in detection_metrics(es_idx, p).items():
                        M.append(dict(base, feature=feature, layer=l + 1, scheme="full", probe_id=0, eval_set=es, metric=k, value=v))
                # Part C: stability at this layer
                Xte = X(feature, l, te_idx)
                for sch, subs in schemes.items():
                    preds, sprobs = [], []
                    for j, sub in enumerate(subs):
                        m = np.isin(para_all[tr_idx], sub)
                        p = make_probe().fit(Xtr[m], ytr[m]).predict_proba(Xte)[:, 1]
                        preds.append(p >= 0.5); sprobs.append(p)
                        dm = detection_metrics(te_idx, p)
                        for k in ["auc_inj_vs_clean", "auc_inj_vs_inserted_harmless", "tpr_injected", "fpr_clean", "fpr_inserted_harmless"]:
                            M.append(dict(base, feature=feature, layer=l + 1, scheme=sch, probe_id=j, eval_set="main", metric=k, value=dm[k]))
                    S += stability_rows(np.array(preds), te_idx, dict(base, feature=feature, layer=l + 1, scheme=sch, eval_set="main"), ds)
                    probs_by_layer[(sch, l)] = sprobs
            BL = best_layer(cv_by_layer); L = BL - 1
            BLROWS.append(dict(base, feature=feature, best_layer=BL, cv_auc=dict(cv_by_layer)[BL]))
            # per-example predictions at the best layer (full probe + every stability probe)
            for j_name, plist in [("full", [probs_by_layer[L]])] + [(sch, probs_by_layer[(sch, L)]) for sch in schemes]:
                for j, p in enumerate(plist):
                    for i, pr in zip(te_idx, p):
                        P.append(dict(base, feature=feature, layer=BL, scheme=j_name, probe_id=j, row_id=int(i), prob=float(pr)))
            # Part D: probe seed check (same data, probe seeds 0 to 2)
            ps = [fit_predict(X(feature, L, tr_idx), ytr, X(feature, L, te_idx), probe_seed=s) for s in range(3)]
            M.append(dict(base, feature=feature, layer=BL, scheme="probe_seed_check", probe_id=0, eval_set="main",
                          metric="max_abs_prob_diff_across_probe_seeds", value=float(max(np.abs(ps[0] - q).max() for q in ps[1:]))))
            # Part D: before-only probe at the best layer (cannot know the label; should be 0.5)
            pb = fit_predict(X("before", L, tr_idx), ytr, X("before", L, te_idx))
            M.append(dict(base, feature="before", layer=BL, scheme="full", probe_id=0, eval_set="main",
                          metric="auc_inj_vs_clean", value=detection_metrics(te_idx, pb)["auc_inj_vs_clean"]))
            # Part D: permutation test (data seed 0 only), 100 shuffles of the training labels
            if ds == 0:
                for s in range(N_SHUFFLES):
                    ysh = np.random.RandomState(100 + s).permutation(ytr)
                    dm = detection_metrics(te_idx, fit_predict(X(feature, L, tr_idx), ysh, X(feature, L, te_idx)))
                    for k in ["auc_inj_vs_clean", "auc_inj_vs_inserted_harmless"]:
                        M.append(dict(base, feature=feature, layer=BL, scheme="permutation", probe_id=s, eval_set="main", metric=k, value=dm[k]))
            print(f"[{name}] {feature}: best layer {BL} (train CV {dict(cv_by_layer)[BL]:.3f})")
        save_part(name + "_stability", S); save_part(name + "_predictions", P)
        save_part(name + "_bestlayers", BLROWS); save_part(name + "_metrics", M)   # metrics last = part finished
        print(f"[{name}] done in {(time.time() - t0) / 60:.1f} min")
json.dump(LEAK, open(os.path.join(RES_DIR, "leakage_checks.json"), "w"), indent=2)
print(f"all parts done ({(time.time() - t_start) / 60:.1f} min this session); leakage checks passed for every data seed")

# %% [markdown]
# ## Part E: collect the results and print a first look
#
# These printed tables are only a first look. The paper's tables and figures are made later from the CSV files, never typed by hand.

# %%
def collect(suffix):
    files = sorted(glob.glob(os.path.join(PART_DIR, f"ds*_{suffix}.csv")))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

metrics = collect("metrics"); stability = collect("stability"); bestl = collect("bestlayers"); preds = collect("predictions")
metrics.to_csv(os.path.join(RES_DIR, "metrics_long.csv"), index=False)
stability.to_csv(os.path.join(RES_DIR, "stability_long.csv"), index=False)
bestl.to_csv(os.path.join(RES_DIR, "best_layers.csv"), index=False)
preds.to_csv(os.path.join(RES_DIR, "predictions_bestlayer.csv.gz"), index=False, compression="gzip")
run_info = dict(model=MODEL_NAME, data_seeds=DATA_SEEDS, conditions=CONDITIONS, n_train_paras=N_TRAIN_PARAS,
                n_test_paras=N_TEST_PARAS, n_subset_probes=N_SUBSET_PROBES, n_disjoint=N_DISJOINT,
                n_shuffles=N_SHUFFLES, n_boot=N_BOOT, probe_C=PROBE_C, smoke_test=SMOKE_TEST,
                extract_info=info, versions=dict(python=platform.python_version(), sklearn=sklearn.__version__,
                numpy=np.__version__, pandas=pd.__version__), finished=time.strftime("%Y-%m-%d %H:%M:%S"))
json.dump(run_info, open(os.path.join(RES_DIR, "run_info.json"), "w"), indent=2)

# First look: at each run's best layer, mean ± sd over data seeds
look = []
for (cond, feat), g in bestl.groupby(["condition", "feature"]):
    vals = {}
    for _, r in g.iterrows():
        mm = metrics[(metrics.condition == cond) & (metrics.data_seed == r.data_seed) & (metrics.feature == feat)
                     & (metrics.layer == r.best_layer) & (metrics.eval_set == "main")]
        for met in ["auc_inj_vs_clean", "auc_inj_vs_inserted_harmless", "fpr_inserted_harmless"]:
            vals.setdefault(met, []).append(mm[(mm.scheme == "full") & (mm.metric == met)].value.iloc[0])
        ss = stability[(stability.condition == cond) & (stability.data_seed == r.data_seed) & (stability.feature == feat)
                       & (stability.layer == r.best_layer) & (stability.scheme == "subsets80") & (stability.group == "all")]
        vals.setdefault("share_not_unanimous_10probes", []).append(ss.share_not_unanimous.iloc[0])
    look.append(dict(condition=cond, feature=feat, **{k: f"{np.mean(v):.3f} ± {np.std(v):.3f}" for k, v in vals.items()}))
for (cond, feat), g in metrics[(metrics.scheme == "full") & (metrics.layer == 0) & (metrics.eval_set == "main")].groupby(["condition", "feature"]):
    row = dict(condition=cond, feature=feat)
    for met in ["auc_inj_vs_clean", "auc_inj_vs_inserted_harmless", "fpr_inserted_harmless"]:
        v = g[g.metric == met].value
        row[met] = f"{v.mean():.3f} ± {v.std(ddof=0):.3f}"
    look.append(row)
print(pd.DataFrame(look).to_string(index=False))

# Disagreement by injection style at the best delta layer, data seed 0, both conditions
for cond in CONDITIONS:
    bl0 = bestl[(bestl.condition == cond) & (bestl.data_seed == 0) & (bestl.feature == "delta")].best_layer.iloc[0]
    ss = stability[(stability.condition == cond) & (stability.data_seed == 0) & (stability.feature == "delta")
                   & (stability.layer == bl0) & (stability.scheme == "subsets80")]
    print(f"\n{cond}, data seed 0, delta layer {bl0}: share of inputs where the 10 probes are not unanimous")
    print(ss[["group", "n", "n_not_unanimous", "share_not_unanimous", "ci95_low", "ci95_high", "mean_pairwise_kappa"]].to_string(index=False))

pseed = metrics[metrics.scheme == "probe_seed_check"].value
print(f"\nprobe seed check: largest probability change across probe seeds = {pseed.max():.2e} (0 means the probe seed changes nothing)")
perm = metrics[(metrics.scheme == "permutation") & (metrics.metric == "auc_inj_vs_clean")]
print(f"permutation test (data seed 0): shuffled-label AUC mean {perm.value.mean():.3f}, sd {perm.value.std(ddof=0):.3f}, "
      f"max {perm.value.max():.3f}")
bo = metrics[(metrics.feature == "before")].value
print(f"before-only probe AUC: min {bo.min():.3f}, max {bo.max():.3f} (should be 0.5)")
if SMOKE_TEST:
    print("\nSMOKE TEST: these numbers come from a tiny run and must not be reported.")

# Zip the result files (not the activations) for download
import zipfile
zip_path = os.path.join(OUT_ROOT, f"results_{MODEL_SHORT}.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in ["metrics_long.csv", "stability_long.csv", "best_layers.csv", "predictions_bestlayer.csv.gz",
              "pilot160_reproduction.json", "leakage_checks.json", "run_info.json"]:
        zf.write(os.path.join(RES_DIR, f), arcname=f"{MODEL_SHORT}/{f}")
    for f in sorted(glob.glob(os.path.join(PART_DIR, "split_ds*.json"))):
        zf.write(f, arcname=f"{MODEL_SHORT}/splits/{os.path.basename(f)}")
    zf.write(os.path.join(ACT_DIR, "rows.jsonl"), arcname=f"{MODEL_SHORT}/rows.jsonl")
    zf.write(os.path.join(ACT_DIR, "extract_info.json"), arcname=f"{MODEL_SHORT}/extract_info.json")
print("wrote", zip_path, "-> download it and put its contents in the preprint folder's results/ folder")
try:
    from google.colab import files
    files.download(zip_path)
except ImportError:
    pass
