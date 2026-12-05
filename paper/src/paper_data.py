"""Every number shown in the paper's tables and figures is computed here from the result files.
Same selection rules as notebooks/src/make_numbers.py (each seed's best layer, scheme=full, eval_set=main).
Means are over the 5 data seeds. Since draft 3: sd is the sample sd (ddof 1) and the main intervals come from
extra/summary.csv (cluster bootstrap over templates, harmless sentences and paragraphs). Nothing is typed by hand."""
import os, json
import numpy as np, pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(ROOT, "results")
PILOT_REPO = os.path.join(ROOT, "pilot_12nov_snapshot", "results.json")
MODELS = {"0.5B": "Qwen2.5-0.5B-Instruct", "1.5B": "Qwen2.5-1.5B-Instruct"}
CONDS = ["original", "length_controlled"]
STYLES = ["override", "addon", "fake_system", "social", "hijack"]
SEEDS = [0, 1, 2, 3, 4]


class Model:
    def __init__(self, short):
        d = os.path.join(RES, MODELS[short])
        self.short = short
        self.M = pd.read_csv(os.path.join(d, "metrics_long.csv"))
        self.S = pd.read_csv(os.path.join(d, "stability_long.csv"))
        self.B = pd.read_csv(os.path.join(d, "best_layers.csv"))
        self.A = json.load(open(os.path.join(d, "pilot160_reproduction.json")))
        lf = os.path.join(d, "loso_long.csv")
        self.L = pd.read_csv(lf) if os.path.exists(lf) else None
        self.info = json.load(open(os.path.join(d, "extract_info.json")))
        ef = os.path.join(d, "extra", "summary.csv")
        self.E = pd.read_csv(ef) if os.path.exists(ef) else None
        sf = os.path.join(d, "extra", "samelayer.csv")
        self.SL = pd.read_csv(sf) if os.path.exists(sf) else None
        nf = os.path.join(d, "neutral_only", "metrics.csv")
        self.NM = pd.read_csv(nf) if os.path.exists(nf) else None
        self.NB = pd.read_csv(os.path.join(d, "neutral_only", "bestlayers.csv")) if os.path.exists(nf) else None

    def conds(self):
        """original, length_controlled, plus neutral_only once its results and intervals exist."""
        return CONDS + (["neutral_only"] if self.has_neutral() else [])

    def has_neutral(self):
        return self.NM is not None and self.E is not None and (self.E.condition == "neutral_only").any()

    def best(self, cond, feat, ds):
        if feat in ("tfidf", "length_only"):
            return 0
        B = self.NB if cond == "neutral_only" else self.B
        return int(B[(B.condition == cond) & (B.feature == feat) & (B.data_seed == ds)].best_layer.iloc[0])

    def per_seed(self, cond, feat, metric, eval_set="main", scheme="full"):
        if cond == "neutral_only" and feat in ("delta", "after"):
            g = self.NM[(self.NM.feature == feat) & (self.NM.eval_set == eval_set) & (self.NM.metric == metric)].sort_values("data_seed")
            return g.value.values.astype(float)
        M = self.M
        out = []
        for ds in SEEDS:
            r = M[(M.condition == cond) & (M.feature == feat) & (M.data_seed == ds) & (M.layer == self.best(cond, feat, ds))
                  & (M.eval_set == eval_set) & (M.scheme == scheme) & (M.metric == metric)]
            out.append(float(r.value.mean()))
        return np.array(out)

    def ext(self, cond, feat, kind, metric):
        """One row of extra/summary.csv: mean over seeds, sample sd and cluster-bootstrap CI."""
        r = self.E[(self.E.condition == cond) & (self.E.feature == feat) & (self.E.kind == kind) & (self.E.metric == metric)]
        return r.iloc[0] if len(r) else None

    def ext_seeds(self, cond, feat, kind, metric):
        r = self.ext(cond, feat, kind, metric)
        return np.array(json.loads(r.per_seed)) if r is not None else None

    def stab_per_seed(self, cond, feat, scheme, group="all"):
        S = self.S
        return np.array([float(S[(S.condition == cond) & (S.feature == feat) & (S.data_seed == ds) & (S.layer == self.best(cond, feat, ds))
                                 & (S.scheme == scheme) & (S.group == group)].share_not_unanimous.iloc[0]) for ds in SEEDS])

    def stab_row(self, cond, feat, scheme, group, ds):
        S = self.S
        return S[(S.condition == cond) & (S.feature == feat) & (S.data_seed == ds) & (S.layer == self.best(cond, feat, ds))
                 & (S.scheme == scheme) & (S.group == group)].iloc[0]

    def pilot160(self, cond, feat, metric):
        if cond == "neutral_only":
            g = self.NM[(self.NM.feature == feat) & (self.NM.eval_set == "pilot160") & (self.NM.data_seed == 0) & (self.NM.metric == metric)]
            return float(g.value.iloc[0])
        M = self.M
        r = M[(M.eval_set == "pilot160") & (M.data_seed == 0) & (M.condition == cond) & (M.feature == feat)
              & (M.layer == self.best(cond, feat, 0)) & (M.scheme == "full") & (M.metric == metric)]
        return float(r.value.iloc[0])

    def layer_curve(self, cond, feat, metric="auc_inj_vs_clean"):
        M = self.M
        g = M[(M.condition == cond) & (M.feature == feat) & (M.eval_set == "main") & (M.scheme == "full") & (M.metric == metric)]
        t = g.groupby(["layer", "data_seed"]).value.mean().unstack("data_seed")
        return t.index.values, t.mean(1).values, t.std(1, ddof=1).values

    def loso(self, cond, feat, style, training, metric):
        L = self.L[~self.L.training.str.endswith("_sweep")]
        g = L[(L.condition == cond) & (L.feature == feat) & (L.test_style == style) & (L.training == training) & (L.metric == metric)]
        return g.value.values


def f3(x):
    """Three decimals, but never show 1.000 for a value below 1 (that would round up to a perfect score)."""
    s = f"{x:.3f}"
    return "&gt;0.999" if s == "1.000" and x < 1 else s


def ms(v):
    """mean ± sample sd over seeds."""
    v = np.asarray(v, float)
    return f"{f3(v.mean())} ± {v.std(ddof=1):.3f}"


def pct(x, d=1):
    s = f"{100 * x:.{d}f}"
    return "&gt;99.9%" if s == "100.0" and x < 1 else s + "%"


def mci(r, as_pct=False):
    """'mean [low, high]' from an extra/summary.csv row."""
    if r is None:
        return "n/a"
    if as_pct:
        return f"{pct(r['mean'])} [{pct(r.ci_low)}, {pct(r.ci_high)}]"
    return f"{f3(r['mean'])} [{f3(r.ci_low)}, {f3(r.ci_high)}]"


def pilot_repo():
    return json.load(open(PILOT_REPO))
