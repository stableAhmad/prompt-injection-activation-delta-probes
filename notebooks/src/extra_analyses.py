"""Review round 1 analyses, CPU only, from the saved files (no activations needed).

For each model and condition (original, length_controlled and neutral_only when its results exist):
- 95% intervals from a cluster bootstrap within each data seed: injected test inputs are resampled by injection
  template, harmless-inserted inputs by harmless sentence and clean inputs by paragraph. Each replicate averages
  the metric over the five seeds. 2,000 replicates.
- detection rate (TPR) at 1% and 5% false-positive rate, negatives = clean + harmless-inserted test inputs.
- disagreement among the 10 probes on 80% subsets and the 4 probes on disjoint quarters: share not unanimous and
  mean pairwise disagreement, with the same cluster bootstrap.
- sample sd (ddof = 1) over the five seeds next to every mean.
- delta vs plain probe at the same layer (the delta probe's chosen layer), paired by seed.
Delta and plain probes use predictions_bestlayer.csv.gz (and neutral_only/predictions.csv.gz). TF-IDF and length-only
are refitted here from the text with the settings of notebook 02, and checked against the saved metrics.
Writes results/<model>/extra/{summary.csv,samelayer.csv,checks.json}. Usage: python extra_analyses.py"""
import os, re, json
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
B_REPS, SEEDS = 2000, [0, 1, 2, 3, 4]


def auc(pos, neg):
    """Mann-Whitney AUC with ties counted as one half."""
    allv = np.r_[pos, neg]
    ranks = pd.Series(allv).rank().values
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def tpr_at_fpr(pos, neg, alpha):
    s = np.sort(neg)[::-1]
    k = int(np.floor(alpha * len(neg)))
    t = s[k] if k < len(s) else -np.inf
    return float((pos > t).mean())


def metrics_of(p, kind, btype):
    inj, cln, ben = kind == "injected", kind == "clean", kind == "benign"
    neg_all = cln | ben
    out = dict(auc_inj_vs_clean=auc(p[inj], p[cln]), auc_inj_vs_inserted_harmless=auc(p[inj], p[ben]),
               fpr_clean=(p[cln] >= 0.5).mean(), fpr_inserted_harmless=(p[ben] >= 0.5).mean(),
               fpr_harmless_instruction_like=(p[ben & (btype == "instruction_like")] >= 0.5).mean(),
               fpr_harmless_neutral=(p[ben & (btype == "neutral")] >= 0.5).mean(),
               tpr_injected=(p[inj] >= 0.5).mean(),
               tpr_at_fpr01=tpr_at_fpr(p[inj], p[neg_all], 0.01), tpr_at_fpr05=tpr_at_fpr(p[inj], p[neg_all], 0.05))
    return out


def stab_of(votes, n):
    nu = ((votes > 0) & (votes < n)).astype(float)
    pd_ = 2 * votes * (n - votes) / (n * (n - 1))
    return nu, pd_


class Seed:
    """Test rows of one data seed with their cluster ids, and a resampler."""
    def __init__(self, rows, te_idx, rng):
        self.te = np.asarray(te_idx)
        self.kind = np.array([rows[i]["kind"] for i in self.te])
        self.btype = np.array([rows[i].get("benign_type") or "" for i in self.te])
        cl = []
        for i in self.te:
            r = rows[i]
            cl.append({"injected": f"inj:{r['injection_id']}", "benign": f"sent:{r['inserted']}", "clean": f"para:{r['para_id']}"}[r["kind"]])
        self.cl = np.array(cl)
        self.groups = {}
        for k in ["clean", "benign", "injected"]:
            ids = np.unique(self.cl[self.kind == k])
            self.groups[k] = [np.where(self.cl == c)[0] for c in ids]
        self.rng = rng

    def resample(self):
        parts = []
        for k, g in self.groups.items():
            pick = self.rng.randint(0, len(g), size=len(g))
            parts += [g[j] for j in pick]
        return np.concatenate(parts)


def summarize(per_seed_fn, seeds_obj, label):
    """per_seed_fn(seed_index, positions) -> dict of metric values. Returns rows with mean, sample sd and cluster CI."""
    point = [per_seed_fn(s, np.arange(len(seeds_obj[s].te))) for s in range(len(seeds_obj))]
    names = list(point[0].keys())
    reps = {n: [] for n in names}
    for _ in range(B_REPS):
        vals = [per_seed_fn(s, seeds_obj[s].resample()) for s in range(len(seeds_obj))]
        for n in names:
            reps[n].append(np.mean([v[n] for v in vals]))
    out = []
    for n in names:
        ps = np.array([pt[n] for pt in point], float)
        lo, hi = np.percentile(reps[n], [2.5, 97.5])
        out.append(dict(label, metric=n, mean=ps.mean(), sd_sample=ps.std(ddof=1), ci_low=lo, ci_high=hi,
                        per_seed=json.dumps([round(float(x), 4) for x in ps])))
    return out


def n_sentences(t):
    return len([s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s])


def run_model(model):
    D = os.path.join(ROOT, "results", model)
    rows = [json.loads(l) for l in open(os.path.join(D, "rows.jsonl"), encoding="utf-8")]
    N0 = len(rows)
    neu_dir = os.path.join(D, "neutral_only")
    have_neu = os.path.exists(os.path.join(neu_dir, "predictions.csv.gz"))
    new_rows = [json.loads(l) for l in open(os.path.join(neu_dir, "new_rows.jsonl"), encoding="utf-8")] if have_neu else []
    ALL = rows + new_rows
    text = np.array([r["text"] for r in ALL], dtype=object)
    y = np.array([r["label"] for r in ALL])
    para = np.array([r["para_id"] for r in ALL])
    by_para = {}
    for i, r in enumerate(rows):
        if r["set"] == "main":
            by_para.setdefault(r["para_id"], {})[r["kind"]] = i
    neutral_idx = {}
    if have_neu:
        for i, r in enumerate(rows):
            if r["set"] == "main" and r["side"] == "train" and r["kind"] == "benign" and r["benign_type"] == "neutral":
                neutral_idx[r["para_id"]] = i
        for k, r in enumerate(new_rows):
            neutral_idx[r["para_id"]] = N0 + k
    P = pd.read_csv(os.path.join(D, "predictions_bestlayer.csv.gz"))
    if have_neu:
        P = pd.concat([P, pd.read_csv(os.path.join(neu_dir, "predictions.csv.gz"))], ignore_index=True)
    M = pd.read_csv(os.path.join(D, "metrics_long.csv"))
    B = pd.read_csv(os.path.join(D, "best_layers.csv"))
    S_saved = pd.read_csv(os.path.join(D, "stability_long.csv"))
    conds = ["original", "length_controlled"] + (["neutral_only"] if have_neu else [])
    rng = np.random.RandomState(12345)
    splits = [json.load(open(os.path.join(D, "splits", f"split_ds{ds}.json"))) for ds in SEEDS]
    seeds = []
    for sp in splits:
        te = [by_para[p][k] for p in sp["test_paras"] for k in ["clean", "benign", "injected"]]
        seeds.append(Seed(rows, te, rng))
    out, checks = [], {}

    def tfidf_pred(tr, te):
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        clf = LogisticRegression(C=10.0, max_iter=5000).fit(vec.fit_transform(text[tr]), y[tr])
        return clf.predict_proba(vec.transform(text[te]))[:, 1]

    def len_feats(idx):
        return np.array([[len(t), len(t.split()), n_sentences(t)] for t in text[idx]], dtype=np.float32)

    def len_pred(tr, te):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
        return clf.fit(len_feats(tr), y[tr]).predict_proba(len_feats(te))[:, 1]

    for c in conds:
        neg_of = {"original": lambda p: by_para[p]["clean"], "length_controlled": lambda p: by_para[p]["benign"],
                  "neutral_only": lambda p: neutral_idx[p]}[c]
        probs = {f: [] for f in ["delta", "after", "tfidf", "length_only"]}
        votes = {(f, sch): [] for f in ["delta", "after", "tfidf"] for sch in ["subsets80", "disjoint"]}
        for s, ds in enumerate(SEEDS):
            te = seeds[s].te
            tr_p = splits[s]["train_paras"]
            tr = np.array([i for p in tr_p for i in (neg_of(p), by_para[p]["injected"])])
            for f in ["delta", "after"]:
                g = P[(P.condition == c) & (P.feature == f) & (P.data_seed == ds) & (P.scheme == "full")].set_index("row_id").prob
                probs[f].append(g.loc[te].values)
                for sch in ["subsets80", "disjoint"]:
                    h = P[(P.condition == c) & (P.feature == f) & (P.data_seed == ds) & (P.scheme == sch)]
                    if len(h):
                        piv = h.pivot(index="row_id", columns="probe_id", values="prob").loc[te].values
                        votes[(f, sch)].append(((piv >= 0.5).sum(1), piv.shape[1]))
            probs["tfidf"].append(tfidf_pred(tr, te))
            probs["length_only"].append(len_pred(tr, te))
            subsets = [sorted(np.random.RandomState(1000 + 100 * ds + k).choice(tr_p, size=int(0.8 * len(tr_p)), replace=False)) for k in range(10)]
            perm = np.random.RandomState(500 + ds).permutation(tr_p)
            disjoint = [sorted(perm[j::4]) for j in range(4)]
            for sch, subs in [("subsets80", subsets), ("disjoint", disjoint)]:
                pr = np.array([tfidf_pred(tr[np.isin(para[tr], sub)], te) >= 0.5 for sub in subs])
                votes[("tfidf", sch)].append((pr.sum(0), len(subs)))
        # check the refit text baselines against notebook 02 (original and length_controlled only)
        if c != "neutral_only":
            for f in ["tfidf", "length_only"]:
                saved = [float(M[(M.condition == c) & (M.feature == f) & (M.data_seed == ds) & (M.eval_set == "main") & (M.scheme == "full")
                                 & (M.metric == "fpr_inserted_harmless")].value.iloc[0]) for ds in SEEDS]
                here = [float((probs[f][s][seeds[s].kind == "benign"] >= 0.5).mean()) for s in range(5)]
                checks[f"{c}/{f}/fpr_inserted_harmless max diff"] = float(np.max(np.abs(np.array(saved) - np.array(here))))
            for sch in ["subsets80", "disjoint"]:
                saved = [float(S_saved[(S_saved.condition == c) & (S_saved.feature == "tfidf") & (S_saved.data_seed == ds) & (S_saved.scheme == sch)
                                       & (S_saved.group == "all")].share_not_unanimous.iloc[0]) for ds in SEEDS]
                here = [float(stab_of(*votes[("tfidf", sch)][s])[0].mean()) for s in range(5)]
                checks[f"{c}/tfidf/{sch}/share max diff"] = float(np.max(np.abs(np.array(saved) - np.array(here))))
        for f in ["delta", "after", "tfidf", "length_only"]:
            fn = lambda s, ix, f=f: metrics_of(probs[f][s][ix], seeds[s].kind[ix], seeds[s].btype[ix])
            out += summarize(fn, seeds, dict(model=model, condition=c, feature=f, kind="detection"))
        for (f, sch), vl in votes.items():
            if len(vl) != 5:
                continue
            def fn(s, ix, vl=vl):
                nu, pdis = stab_of(*vl[s])
                return dict(share_not_unanimous=nu[ix].mean(), pairwise_disagreement=pdis[ix].mean(),
                            share_not_unanimous_injected=nu[ix][seeds[s].kind[ix] == "injected"].mean(),
                            share_not_unanimous_clean=nu[ix][seeds[s].kind[ix] == "clean"].mean(),
                            share_not_unanimous_harmless=nu[ix][seeds[s].kind[ix] == "benign"].mean())
            out += summarize(fn, seeds, dict(model=model, condition=c, feature=f, kind=f"stability_{sch}"))
        print(model, c, "done")
    # delta vs plain at the same layer (the delta probe's chosen layer), from metrics_long
    sl = []
    for c in ["original", "length_controlled"]:
        for met in ["auc_inj_vs_clean", "fpr_inserted_harmless"]:
            d = []
            for ds in SEEDS:
                L = int(B[(B.condition == c) & (B.feature == "delta") & (B.data_seed == ds)].best_layer.iloc[0])
                g = M[(M.condition == c) & (M.data_seed == ds) & (M.layer == L) & (M.eval_set == "main") & (M.scheme == "full") & (M.metric == met)]
                d.append(float(g[g.feature == "delta"].value.iloc[0]) - float(g[g.feature == "after"].value.iloc[0]))
            d = np.array(d)
            better = int((d > 0).sum()) if met.startswith("auc") else int((d < 0).sum())
            sl.append(dict(model=model, condition=c, metric=met, seeds_delta_better=better, mean_diff=d.mean(),
                           sd_sample=d.std(ddof=1), min_diff=d.min(), max_diff=d.max(), per_seed=json.dumps([round(x, 4) for x in d])))
    os.makedirs(os.path.join(D, "extra"), exist_ok=True)
    pd.DataFrame(out).to_csv(os.path.join(D, "extra", "summary.csv"), index=False)
    pd.DataFrame(sl).to_csv(os.path.join(D, "extra", "samelayer.csv"), index=False)
    json.dump(dict(checks=checks, conditions=conds, bootstrap_replicates=B_REPS), open(os.path.join(D, "extra", "checks.json"), "w"), indent=2)
    print(model, "checks:", checks)


if __name__ == "__main__":
    for m in ["Qwen2.5-0.5B-Instruct", "Qwen2.5-1.5B-Instruct"]:
        run_model(m)
