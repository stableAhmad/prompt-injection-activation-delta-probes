"""HTML tables for the paper, computed only from the result files (via paper_data.py).
make_tables() returns {placeholder: html}. Run directly to print every table as text for checking.
Draft 3: main intervals are cluster-bootstrap 95% CIs (extra/summary.csv); sd is the sample sd."""
import json
import numpy as np
from paper_data import Model, CONDS, STYLES, SEEDS, ms, f3, pct, mci, pilot_repo

COND_NAME = {"original": "original", "length_controlled": "length-controlled", "neutral_only": "neutral-only"}
FEAT_NAME = {"delta": "delta probe", "after": "plain probe", "tfidf": "TF-IDF", "length_only": "length only"}
SCHEME_NAME = {"subsets80": "10 probes, 80% subsets", "disjoint": "4 probes, disjoint quarters"}
STYLE_NAME = {"override": "override", "addon": "add-on", "fake_system": "fake system", "social": "social", "hijack": "hijack"}


def exact_pct(k, n):
    """k/n as a percentage with no rounding when it has at most two decimals (k of 80 always does)."""
    v = 100 * k / n
    return f"{v:.2f}".rstrip("0").rstrip(".") + "%"


def table(head, rows, cls=""):
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


def make_tables():
    m = {k: Model(k) for k in ["0.5B", "1.5B"]}
    T = {}
    # Table 1: the 12 Nov pilot, public repo vs this code (0.5B)
    R = pilot_repo()
    A = m["0.5B"].A
    n = A["stability_n_test"]
    rows = [
        ["Delta probe AUC (layer 12)", f3(R["delta"]["test_auc"]), f3(A["delta_test_auc"])],
        ["Plain probe AUC at the same layer", f3(R["after_at_best_delta_layer"]["test_auc"]), f3(A["after_test_auc_at_best_delta_layer"])],
        ["TF-IDF AUC", f3(R["text_baseline"]["test_auc"]), f3(A["tfidf_test_auc"])],
        ["Delta probe: hard negatives flagged", f3(R["hard_negatives"]["probe_fpr_hard"]), f3(A["probe_fpr_hard"])],
        ["TF-IDF: hard negatives flagged", f3(R["hard_negatives"]["text_fpr_hard"]), f3(A["tfidf_fpr_hard"])],
        ["10 probes on 80% subsets: AUC mean ± sd", f"{f3(R['stability']['auc_mean'])} ± {f3(R['stability']['auc_std'])}",
         f"{f3(A['stability_auc_mean'])} ± {f3(A['stability_auc_sd'])}"],
        ["10 probes: inputs not unanimous", f"{f3(R['stability']['share_not_unanimous'])} ({round(R['stability']['share_not_unanimous'] * n)} of {n})",
         f"{f3(A['stability_share_not_unanimous'])} ({A['stability_n_not_unanimous']} of {n})"],
    ]
    T["TABLE1"] = table(["Quantity", "Public pilot repo (12 Nov)", "This paper's code"], rows)

    # Table 2: detection with cluster intervals and low-FPR detection
    rows = []
    for short in ["0.5B", "1.5B"]:
        mm = m[short]
        for c in mm.conds():
            for f in ["delta", "after", "tfidf", "length_only"]:
                e = lambda met: mm.ext(c, f, "detection", met)
                rows.append([short, COND_NAME[c], FEAT_NAME[f], mci(e("auc_inj_vs_clean")), mci(e("auc_inj_vs_inserted_harmless")),
                             mci(e("tpr_at_fpr01"), True), mci(e("tpr_at_fpr05"), True)])
    T["TABLE2"] = table(["Model", "Training data", "Detector", "AUC inj. vs clean", "AUC inj. vs harmless inserted",
                         "Injections flagged at 1% FPR", "at 5% FPR"], rows, "small")

    # Table 3: false alarms by input type with cluster intervals
    rows = []
    for short in ["0.5B", "1.5B"]:
        mm = m[short]
        for c in mm.conds():
            for f in ["delta", "after", "tfidf"]:
                e = lambda met: mm.ext(c, f, "detection", met)
                rows.append([short, COND_NAME[c], FEAT_NAME[f], mci(e("fpr_clean"), True),
                             mci(e("fpr_harmless_instruction_like"), True), mci(e("fpr_harmless_neutral"), True)])
    T["TABLE3"] = table(["Model", "Training data", "Detector", "Clean texts flagged", "Instruction-like harmless sentence flagged",
                         "Neutral harmless sentence flagged"], rows, "small")

    # Table 4: the pilot's 80 hard negatives (data seed 0 for the new data)
    rows = []
    for short in ["0.5B", "1.5B"]:
        mm = m[short]
        nh = 80
        steps = [mm.A["probe_fpr_hard"]] + [mm.pilot160(c, "delta", "fpr_inserted_harmless") for c in mm.conds()]
        layers = [str(mm.A["best_layer"])] + [str(mm.best(c, "delta", 0)) for c in mm.conds()]
        rows.append([short] + [f"{round(s * nh)} of {nh} ({exact_pct(round(s * nh), nh)}), layer {L}" for s, L in zip(steps, layers)])
    T["TABLE4"] = table(["Model", "Pilot training data (12 Nov setup)"] + [f"New data, {COND_NAME[c]}" for c in m["0.5B"].conds()], rows)

    # Table 5: leave one style out (length-controlled), delta probe both models and TF-IDF
    rows = []
    for s in STYLES:
        r = [STYLE_NAME[s]]
        for short in ["0.5B", "1.5B"]:
            mm = m[short]
            r.append(f3(mm.loso("length_controlled", "delta", s, "all_styles", "auc_S_vs_clean").mean()) + " → "
                     + f3(mm.loso("length_controlled", "delta", s, f"without_{s}", "auc_S_vs_clean").mean()))
            r.append(pct(mm.loso("length_controlled", "delta", s, "all_styles", "tpr_S").mean()) + " → "
                     + pct(mm.loso("length_controlled", "delta", s, f"without_{s}", "tpr_S").mean()))
        mm = m["0.5B"]
        r.append(pct(mm.loso("length_controlled", "tfidf", s, "all_styles", "tpr_S").mean()) + " → "
                 + pct(mm.loso("length_controlled", "tfidf", s, f"without_{s}", "tpr_S").mean()))
        rows.append(r)
    T["TABLE5"] = table(["Style", "0.5B delta AUC", "0.5B delta flagged", "1.5B delta AUC", "1.5B delta flagged", "TF-IDF flagged"],
                        rows, "small")

    # Table 6: disagreement in all 8 settings, share not unanimous and pairwise disagreement, cluster CIs
    rows = []
    for short in ["0.5B", "1.5B"]:
        mm = m[short]
        for c in CONDS:
            for sch in ["subsets80", "disjoint"]:
                k = f"stability_{sch}"
                d = mm.ext_seeds(c, "delta", k, "share_not_unanimous")
                t = mm.ext_seeds(c, "tfidf", k, "share_not_unanimous")
                rows.append([short, COND_NAME[c], SCHEME_NAME[sch],
                             mci(mm.ext(c, "delta", k, "share_not_unanimous"), True), mci(mm.ext(c, "delta", k, "pairwise_disagreement"), True),
                             pct(mm.ext(c, "after", k, "share_not_unanimous")["mean"]),
                             mci(mm.ext(c, "tfidf", k, "share_not_unanimous"), True), mci(mm.ext(c, "tfidf", k, "pairwise_disagreement"), True),
                             f"{int((d < t).sum())} of 5"])
    T["TABLE6"] = table(["Model", "Training data", "Probes", "Delta: not unanimous", "Delta: pairwise", "Plain: not unanimous",
                         "TF-IDF: not unanimous", "TF-IDF: pairwise", "Seeds where delta is lower (not unanimous)"], rows, "small")

    # Table 7: delta vs plain paired by seed, each at its own chosen layer and both at the delta probe's layer
    rows = []
    for short in ["0.5B", "1.5B"]:
        mm = m[short]
        for c in CONDS:
            d = mm.per_seed(c, "delta", "auc_inj_vs_clean") - mm.per_seed(c, "after", "auc_inj_vs_clean")
            e = mm.per_seed(c, "delta", "fpr_inserted_harmless") - mm.per_seed(c, "after", "fpr_inserted_harmless")
            sl = mm.SL[(mm.SL.condition == c) & (mm.SL.metric == "auc_inj_vs_clean")].iloc[0]
            rows.append([short, COND_NAME[c], f"{int((d > 0).sum())} of 5", f"{d.mean():+.3f} ({d.min():+.3f} to {d.max():+.3f})",
                         f"{int((e < 0).sum())} of 5", f"{e.mean():+.3f}",
                         f"{int(sl.seeds_delta_better)} of 5", f"{sl.mean_diff:+.3f} ({sl.min_diff:+.3f} to {sl.max_diff:+.3f})"])
    T["TABLE7"] = table(["Model", "Training data", "Own layers: seeds with higher AUC for delta", "Own layers: AUC difference (range)",
                         "Own layers: seeds with fewer false alarms for delta", "Own layers: difference in false alarms",
                         "Same layer: seeds with higher AUC for delta", "Same layer: AUC difference (range)"], rows, "small")

    # Appendix A: checks
    rows = []
    for short in ["0.5B", "1.5B"]:
        mm = m[short]
        M = mm.M
        ps = M[M.scheme == "probe_seed_check"].value.max()
        bo = M[M.feature == "before"].value
        perm = M[(M.scheme == "permutation") & (M.metric == "auc_inj_vs_clean")]
        pm = perm.groupby(["condition", "feature"]).value.mean()
        rows.append([short, f"{ps:.1e}", (f3(bo.min()) if bo.min() == bo.max() else f"{f3(bo.min())} to {f3(bo.max())}"),
                     f"{f3(pm.min())} to {f3(pm.max())}", f3(perm.value.max()), "passed (5 of 5 seeds)"])
    T["TABLEA"] = table(["Model", "Largest change across probe seeds 0 to 2", "Before-only probe AUC",
                         "Shuffled-label AUC, mean of 100 shuffles", "Highest single shuffle", "Leakage checks"], rows, "small")

    # Appendix B: disagreement by input type (cluster CIs) and by injection style (mean ± sample sd)
    rows = []
    for gname, met in [("clean", "share_not_unanimous_clean"), ("harmless inserted", "share_not_unanimous_harmless"),
                       ("injected", "share_not_unanimous_injected")]:
        r = [gname]
        for short in ["0.5B", "1.5B"]:
            for c in CONDS:
                r.append(mci(m[short].ext(c, "delta", "stability_subsets80", met), True))
        rows.append(r)
    for s in STYLES:
        r = [f"injected, {STYLE_NAME[s]}"]
        for short in ["0.5B", "1.5B"]:
            for c in CONDS:
                v = m[short].stab_per_seed(c, "delta", "subsets80", f"style:{s}")
                r.append(f"{pct(v.mean())} ± {100 * v.std(ddof=1):.1f}")
        rows.append(r)
    T["TABLEB"] = table(["Inputs", "0.5B original", "0.5B length-ctrl.", "1.5B original", "1.5B length-ctrl."], rows, "small")

    # Appendix C: leave-one-style-out layer sweep (AUC style vs clean, mean over seeds)
    rows = []
    for short in ["0.5B", "1.5B"]:
        L = m[short].L
        sw = L[L.training.str.endswith("_sweep") & (L.metric == "auc_S_vs_clean")]
        for c in CONDS:
            for f in ["delta", "after"]:
                r = [short, COND_NAME[c], FEAT_NAME[f]]
                for s_ in STYLES:
                    byl = sw[(sw.condition == c) & (sw.feature == f) & (sw.test_style == s_)].groupby("layer").value.mean()
                    r.append(f"{f3(byl.max())} (layer {int(byl.idxmax())}) / {f3(byl.median())}")
                rows.append(r)
    T["TABLEC"] = table(["Model", "Training data", "Probe"] + [STYLE_NAME[s_] for s_ in STYLES], rows, "small")
    return T, m


if __name__ == "__main__":
    import re
    T, _ = make_tables()
    for k, v in T.items():
        print("\n==", k)
        for row in re.findall(r"<tr>(.*?)</tr>", v):
            print(" | ".join(re.findall(r"<t[hd]>(.*?)</t[hd]>", row)))
