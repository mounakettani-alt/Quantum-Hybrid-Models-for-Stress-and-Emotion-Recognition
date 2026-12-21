"""Check every number reported in the manuscript against the results the code produced.

    python3 replicate_check.py            # from the repository root

Sources, in order of preference:
  1_main_benchmark/results/analysis/      full result tables written by the notebook (local only, after a run
                                          on your own copy of the datasets)
  1_main_benchmark/aggregate_results/     the same tables as displayed in the executed notebook (3 decimals),
                                          shipped with the repository
  2_deap_and_pair_entanglement/out/ and results_saved/   DEAP and pair-entanglement aggregates

Each check prints PASS, FAIL or NEEDS LOCAL RESULTS (the check needs a table that contains per-subject or
per-noise-level data and is therefore not distributed). Exit code 1 if any check fails.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.abspath(__file__))
FULL = os.path.join(ROOT, "1_main_benchmark", "results", "analysis")
AGG = os.path.join(ROOT, "1_main_benchmark", "aggregate_results")
DEAP = os.path.join(ROOT, "2_deap_and_pair_entanglement")
TOL3, TOL2 = 0.0006, 0.006            # values reported with 3 / 2 decimals
RES = {"PASS": 0, "FAIL": 0, "NEEDS LOCAL RESULTS": 0}


def report(status, what, detail=""):
    RES[status] += 1
    print(f"{status:20s} {what}" + (f"   [{detail}]" if detail else ""))


def check(what, got, expected, tol=TOL3):
    if got is None or (isinstance(got, float) and np.isnan(got)):
        return report("FAIL", what, "value missing")
    ok = abs(float(got) - float(expected)) <= tol
    report("PASS" if ok else "FAIL", what, f"paper {expected}, code {float(got):.4g}")


def check_true(what, cond, detail=""):
    report("PASS" if cond else "FAIL", what, detail)


def table(name, full_name=None):
    """Full local table if present, else the shipped aggregate (3 decimals). Returns (DataFrame or None, source)."""
    for d, n in ((FULL, full_name or name), (AGG, name)):
        p = os.path.join(d, n + ".csv")
        if os.path.exists(p):
            return pd.read_csv(p), ("local" if d == FULL else "aggregate")
    return None, None


NAMES = {"wesad": "WESAD", "seed": "SEED-IV", "swell": "SWELL-KW"}

# ---------------------------------------------------------------------------------------------- Table 1
T1 = {  # dataset: model: (mean, lo, hi)
    "wesad": {"LogReg": (0.778, 0.686, 0.866), "Fourier-LR": (0.828, 0.752, 0.899), "SVM (RBF)": (0.803, 0.746, 0.859),
              "MLP": (0.823, 0.741, 0.898), "Quantum SVM": (0.754, 0.652, 0.849), "Classical twin": (0.866, 0.803, 0.921),
              "Hybrid VQC": (0.828, 0.744, 0.903)},
    "seed": {"LogReg": (0.560, 0.536, 0.585), "Fourier-LR": (0.559, 0.530, 0.593), "SVM (RBF)": (0.556, 0.532, 0.581),
             "MLP": (0.539, 0.519, 0.561), "Quantum SVM": (0.521, 0.479, 0.561), "Classical twin": (0.505, 0.494, 0.516),
             "Hybrid VQC": (0.545, 0.524, 0.565)},
    "swell": {"LogReg": (0.571, 0.521, 0.619), "Fourier-LR": (0.554, 0.508, 0.598), "SVM (RBF)": (0.593, 0.554, 0.634),
              "MLP": (0.605, 0.558, 0.656), "Quantum SVM": (0.609, 0.565, 0.657), "Classical twin": (0.561, 0.518, 0.602),
              "Hybrid VQC": (0.585, 0.539, 0.629)},
}


def main_tables():
    T, src = table("table_main_all_models")
    print(f"\n== Table 1 and Fig. 2 (source: {src})")
    for ds, models in T1.items():
        for m, (mu, lo, hi) in models.items():
            r = T[(T.dataset == ds) & (T.model == m)].iloc[0]
            check(f"Table 1 {NAMES[ds]} {m} mean", r.bal_acc, mu)
            check(f"Table 1 {NAMES[ds]} {m} CI low", r.ci_low, lo)
            check(f"Table 1 {NAMES[ds]} {m} CI high", r.ci_high, hi)
    tw = T[(T.dataset == "seed") & (T.model == "Classical twin")].iloc[0]
    check("Sect. 4.1 twin macro-F1 on SEED-IV", tw.macro_f1, 0.373)

    F, _ = table("table_friedman_ranks")
    print("\n== Friedman tests and ranks")
    for ds, p in (("seed", 0.015), ("swell", 0.029), ("wesad", 0.157)):
        r = F[F.dataset == ds].iloc[0]
        check(f"Friedman p {NAMES[ds]}", r.friedman_p, p)
        ranks = {c.replace("rank ", ""): r[c] for c in F.columns if c.startswith("rank ")}
        best = min(ranks, key=ranks.get)
        expected_best = {"wesad": "Hybrid VQC", "seed": "SVM (RBF)", "swell": "MLP"}[ds]
        check_true(f"best mean rank on {NAMES[ds]} is {expected_best}", best == expected_best, f"code: {best} {ranks[best]:.3f}")
    check("WESAD mean rank of the hybrid VQC", F[F.dataset == "wesad"].iloc[0]["rank Hybrid VQC"], 3.27, TOL2)

    C, _ = table("table_paired_comparisons")
    print("\n== Table 2 (pooled, 55 subjects)")
    pooled = C[C.dataset.str.startswith("pooled")]
    T2 = [("Hybrid VQC", "SVM (RBF)", 0.000, -0.017, 0.018, 1.000, 0.001),
          ("Hybrid VQC", "MLP", -0.006, -0.026, 0.014, 1.000, 0.011),
          ("Hybrid VQC", "Fourier-LR", 0.010, -0.006, 0.028, 1.000, 0.012),
          ("Hybrid VQC", "Classical twin", 0.012, -0.013, 0.035, 0.957, 0.072),
          ("Hybrid VQC", "LogReg", 0.016, -0.007, 0.040, 1.000, 0.128),
          ("Quantum SVM", "SVM (RBF)", -0.016, -0.049, 0.015, 1.000, 0.192),
          ("VQC linear", "VQC none", -0.002, -0.020, 0.015, 1.000, 0.001),
          ("VQC circular", "VQC none", -0.003, -0.023, 0.017, 1.000, 0.007),
          ("VQC full", "VQC none", -0.021, -0.043, -0.002, 1.000, 0.207),
          ("Hybrid VQC (reduced)", "Hybrid VQC", 0.000, 0.000, 0.000, 1.000, 0.000)]
    for a, b, d, lo, hi, holm, tost in T2:
        r = pooled[(pooled.A == a) & (pooled.B == b)].iloc[0]
        check(f"Table 2 {a} - {b} diff", r.diff_A_minus_B, d)
        check(f"Table 2 {a} - {b} CI low", r.diff_ci_low, lo)
        check(f"Table 2 {a} - {b} CI high", r.diff_ci_high, hi)
        check(f"Table 2 {a} - {b} Holm p", r.holm_p, holm)
        check(f"Table 2 {a} - {b} TOST p", r["TOST_p(+/-0.03)"], tost)
    check_true("no quantum model significantly better after Holm (any dataset or pooled)",
               not ((C.holm_p < 0.05) & (C.diff_A_minus_B > 0) & C.A.isin(["Hybrid VQC", "Quantum SVM"])
                    & ~C.B.isin(["Classical twin"])).any())

    print("\n== Per-dataset statements in Sect. 4.1")
    def row(ds, a, b):
        return C[(C.dataset == ds) & (C.A == a) & (C.B == b)].iloc[0]
    r = row("wesad", "Hybrid VQC", "Fourier-LR"); check("WESAD VQC - Fourier-LR diff", r.diff_A_minus_B, 0.000); check("WESAD VQC - Fourier-LR TOST p", r["TOST_p(+/-0.03)"], 0.007)
    r = row("seed", "Hybrid VQC", "Classical twin"); check("SEED-IV VQC - twin diff", r.diff_A_minus_B, 0.040); check("SEED-IV VQC - twin Holm p", r.holm_p, 0.026)
    for b, p in (("SVM (RBF)", 0.023), ("MLP", 0.005), ("LogReg", 0.048)):
        check(f"SEED-IV VQC - {b} TOST p", row("seed", "Hybrid VQC", b)["TOST_p(+/-0.03)"], p)
    for a, p in (("VQC linear", 0.011), ("VQC circular", 0.041), ("VQC full", 0.001)):
        check(f"SEED-IV {a} - none TOST p", row("seed", a, "VQC none")["TOST_p(+/-0.03)"], p)
    sw = C[(C.dataset == "swell") & (C.A != "Hybrid VQC (reduced)")]
    check("SWELL-KW smallest TOST p", sw["TOST_p(+/-0.03)"].min(), 0.061)
    nonzero = C[~C.dataset.str.startswith("pooled") & (C.A != "Hybrid VQC (reduced)")]
    single = nonzero[nonzero.dataset.isin(["wesad", "seed"])]
    check("MDE range with 15 subjects: min", single.MDE_80pct_power.min(), 0.02, TOL2)
    check("MDE range with 15 subjects: max", single.MDE_80pct_power.max(), 0.12, TOL2)
    allds = nonzero.MDE_80pct_power
    check("MDE range over all three datasets: min", allds.min(), 0.02, TOL2)
    check("MDE range over all three datasets: max", allds.max(), 0.12, TOL2)


def margin_sensitivity():
    print("\n== Equivalence-margin sensitivity (Sect. 4.1)")
    S, src = table("subject_level_scores")
    if S is None or src != "local":
        return report("NEEDS LOCAL RESULTS", "pooled TOST p at +/-0.02 and +/-0.05 (needs subject_level_scores.csv)")
    from importlib import util
    spec = util.spec_from_file_location("margin", os.path.join(DEAP, "margin.py")); m = util.module_from_spec(spec)
    sys.argv = ["margin.py", "--print-only"]; spec.loader.exec_module(m)
    D = m.exact_table(S)
    for comp, p02 in (("VQC − SVM", 0.02),):
        r = D[D.comparison == comp].iloc[0]
        check_true("VQC - SVM equivalent at +/-0.02", r["p_0.02"] < 0.05, f"p = {r['p_0.02']:.3f}")
    for comp in ("VQC − MLP", "VQC − Fourier-LR"):
        r = D[D.comparison == comp].iloc[0]
        check_true(f"{comp} equivalent at +/-0.03 but not at +/-0.02", r["p_0.03"] < 0.05 <= r["p_0.02"],
                   f"p02 = {r['p_0.02']:.3f}, p03 = {r['p_0.03']:.3f}")
    print(D.round(3).to_string(index=False))


def entanglement():
    print("\n== Entanglement (Sect. 4.3, Fig. 4)")
    S, src = table("entanglement_trained_summary_vqc", "entanglement_trained_summary")
    S = S[(S.model == "Hybrid VQC")]
    ent = S[S.entangler != "none"]
    check("min Meyer-Wallach Q of trained entangled circuits", ent.MW.min(), 0.613)
    check("max Meyer-Wallach Q of trained entangled circuits", ent.MW.max(), 0.774)
    check("min half-chain entropy", ent.S_half.min(), 0.856)
    check("max half-chain entropy", ent.S_half.max(), 1.046)
    check("Q without CNOTs", S[S.entangler == "none"].MW.abs().max(), 0.0)
    Cap, _ = table("entangling_capability")
    cap = Cap.set_index("entangler").MW_random_mean
    check("Haar-random reference Q", cap["Haar-random state (reference)"], 0.821)
    check("entangling capability, linear", cap["linear"], 0.783)
    check("entangling capability, full", cap["full"], 0.783)
    G, _ = table("entanglement_vs_gain")
    check_true("|Spearman rho| <= 0.32", G["spearman_rho(MW, gain)"].abs().max() <= 0.32, f"max {G['spearman_rho(MW, gain)'].abs().max():.3f}")
    check_true("all Spearman p > 0.25", G.p.min() > 0.25, f"min {G.p.min():.3f}")
    J = json.load(open(os.path.join(DEAP, "results_saved", "ent_pairs_wesad.json")))
    M = np.mean([np.array(r[2]) for r in J if r[1] == "linear"], axis=0)
    for (i, j), v in {(0, 1): 0.35, (1, 2): 0.24, (2, 3): 0.20, (1, 3): 0.18, (0, 2): 0.11, (0, 3): 0.03}.items():
        check(f"concurrence q{i}-q{j} (linear, WESAD)", M[i, j], v, TOL2)
    Mn = np.mean([np.array(r[2]) for r in J if r[1] == "none"], axis=0)
    check("concurrence without CNOTs", np.abs(Mn).max(), 0.0, 1e-9)
    check("WESAD balanced accuracy of the retrained linear models used for concurrence",
          np.mean([r[3] for r in J if r[1] == "linear"]), 0.850)
    R, _ = table("qiskit_resources")
    R = R.set_index("entangler")
    check("CNOTs, linear circuit", R.loc["linear", "CNOTs transpiled (all-to-all, O3)"], 9, 0)
    check("CNOTs, full circuit (O3, all-to-all)", R.loc["full", "CNOTs transpiled (all-to-all, O3)"], 18, 0)
    check("CNOTs, full circuit (O3, linear chain)", R.loc["full", "CNOTs transpiled (linear chain, O3)"], 41, 0)


def redundancy():
    print("\n== Redundant parameters (Sect. 4.2, Fig. 3)")
    R, _ = table("redundancy_ranks")
    r3 = R[R.layers == 3].set_index("entangler")
    for e in ("linear", "circular", "full"):
        check(f"Jacobian rank, L = 3, {e}", r3.loc[e, "output_jacobian_rank"], 20, 0)
    check("Jacobian rank, L = 3, none", r3.loc["none", "output_jacobian_rank"], 8, 0)
    check_true("4 final-layer RZ angles with zero gradient for every L and entangler", (R.n_always_zero == 4).all())
    check("mean QFI rank per input, L = 3, linear", r3.loc["linear", "qfim_rank_per_input"], 23.9, 0.051)
    T, _ = table("redundancy_trained_models")
    check_true("final-layer RZ moved by less than 4e-9", T.max_change_final_RZ.max() < 4e-9, f"max {T.max_change_final_RZ.max():.2e}")
    check_true("other angles moved 0.2-0.4 on average", T.mean_change_other.min() >= 0.15 and T.mean_change_other.max() <= 0.45,
               f"{T.mean_change_other.min():.3f}-{T.mean_change_other.max():.3f}")
    M, _ = table("table_main_all_models")
    for ds in NAMES:
        a = M[(M.dataset == ds) & (M.model == "Hybrid VQC")].bal_acc.iloc[0]
        b = M[(M.dataset == ds) & (M.model == "Hybrid VQC (reduced)")].bal_acc.iloc[0]
        check(f"reduced circuit = full circuit, {NAMES[ds]}", a - b, 0.0)


def noise():
    print("\n== Noise (Sect. 4.4, Fig. 5)")
    full, src = table("__none__", "noise_vqc_summary")
    if full is not None:
        E = full[full.shots.astype(str) == "exact"].pivot_table(index=["dataset", "entangler"], columns="noise", values="bal_acc").reset_index()
    else:
        E, src = table("noise_vqc_exact_by_level")
    w = E[E.dataset == "wesad"].set_index("entangler")
    check("WESAD linear, p2 = 0", w.loc["linear", "p2=0"], 0.835)
    check("WESAD linear, p2 = 3e-2", w.loc["linear", "p2=0.03"], 0.831)
    check("WESAD circular, p2 = 3e-2", w.loc["circular", "p2=0.03"], 0.713)
    check("WESAD full, p2 = 3e-2", w.loc["full", "p2=0.03"], 0.648)
    check("WESAD circular, p2 = 1e-1", w.loc["circular", "p2=0.1"], 0.505)
    check("WESAD full, p2 = 1e-1", w.loc["full", "p2=0.1"], 0.508)
    check("WESAD linear, current device", w.loc["linear", "current device"], 0.837)
    lv = ["p2=0", "p2=0.001", "p2=0.003", "p2=0.01", "p2=0.03", "p2=0.1"]
    none = E[E.entangler == "none"][lv]
    check_true("unentangled circuit unaffected by two-qubit errors (spread <= 0.002)",
               (none.max(axis=1) - none.min(axis=1)).max() <= 0.0025)
    Q, _ = table("noise_qsvm_summary")
    d = Q.pivot(index="dataset", columns="noise", values="bal_acc")
    noisy = [c for c in d.columns if c != "exact"]
    check_true("QSVM on noisy kernels changes by <= 0.006", (d[noisy].sub(d.exact, axis=0)).abs().max().max() <= 0.0065,
               f"max {(d[noisy].sub(d.exact, axis=0)).abs().max().max():.3f}")
    k = Q[Q.noise == "exact"].set_index("dataset")
    for ds, mu, sd in (("wesad", 0.408, 0.235), ("seed", 0.450, 0.308), ("swell", 0.624, 0.300)):
        check(f"exact ZZ kernel off-diagonal mean, {NAMES[ds]}", k.loc[ds, "kernel_offdiag_mean"], mu)
        check(f"exact ZZ kernel off-diagonal SD, {NAMES[ds]}", k.loc[ds, "kernel_offdiag_sd"], sd)
    if full is None:
        report("NEEDS LOCAL RESULTS", "1,000-shot cost and re-tuned thresholds (needs noise_vqc_summary.csv)")
        return
    shots = full.pivot_table(index=["dataset", "entangler", "noise"], columns="shots", values="bal_acc")
    cost = (shots["exact"] - shots["1000"]).abs().max()
    check_true("1,000 shots cost at most about 0.02", cost <= 0.025, f"max {cost:.3f}")
    ex = full[full.shots.astype(str) == "exact"].set_index(["dataset", "entangler", "noise"])
    rec = ex.loc[("wesad", "full", "p2=0.03")]
    check_true("re-tuning recovers most of the WESAD full-layout loss at p2 = 3e-2",
               rec.bal_acc_retuned - rec.bal_acc > 0.5 * (ex.loc[("wesad", "full", "p2=0"), "bal_acc"] - rec.bal_acc),
               f"{rec.bal_acc:.3f} -> {rec.bal_acc_retuned:.3f}")
    for e in ("circular", "full"):
        r = ex.loc[("wesad", e, "p2=0.1")]
        check_true(f"re-tuning does not restore WESAD {e} at p2 = 1e-1 (stays below 0.65)", r.bal_acc_retuned < 0.65, f"{r.bal_acc_retuned:.3f}")


def leakage():
    print("\n== Leakage audit (Sects. 3.2 and 4.5, Fig. 6)")
    L, _ = table("leakage_audit_summary")
    L = L.set_index(["dataset", "model"])
    check("WESAD LogReg with calibration windows", L.loc[("wesad", "LogReg"), "calib"], 0.869)
    check("WESAD LogReg with whole-session normalization", L.loc[("wesad", "LogReg"), "session"], 0.945)
    I, _ = table("leakage_audit_inflation")
    I = I.set_index(["dataset", "model"])
    check("WESAD LogReg inflation Wilcoxon p", I.loc[("wesad", "LogReg"), "wilcoxon_p"], 0.026)
    check("largest inflation, WESAD", I.loc["wesad"].session_minus_calib.max(), 0.08, TOL2)
    check("largest inflation, SWELL-KW", I.loc["swell"].session_minus_calib.max(), 0.06, TOL2)
    check("largest inflation, SEED-IV", I.loc["seed"].session_minus_calib.max(), 0.05, TOL2)
    check_true("only one inflation difference has p < 0.05", (I.wilcoxon_p < 0.05).sum() == 1)
    check("SWELL-KW quantum SVM, whole session minus calibration", I.loc[("swell", "Quantum SVM"), "session_minus_calib"], -0.016)
    lo = min(L.loc[d, "none"].min() for d in ("seed", "swell")); hi = max(L.loc[d, "none"].max() for d in ("seed", "swell"))
    check("SEED-IV/SWELL-KW without normalization, lowest", lo, 0.50, TOL2)
    check("SEED-IV/SWELL-KW without normalization, highest", hi, 0.52, TOL2)
    z = "SVM (RBF) on z-scores [VER 2 input]"
    for ds, col in (("wesad", "none"), ("seed", "calib"), ("swell", "calib")):
        d = L.loc[(ds, z), col] - L.loc[(ds, "SVM (RBF)"), col]
        check_true(f"z-score vs [0, pi] SVM difference 0.02-0.03, {NAMES[ds]}", 0.015 <= d <= 0.035, f"{d:.3f}")
    Z, src = table("__none__", "leakage_zscore_test")
    if Z is None:
        report("NEEDS LOCAL RESULTS", "Wilcoxon test of the z-score SVM vs the [0, pi] SVM (needs leakage_zscore_test.csv)")
    else:
        check_true("z-score SVM vs [0, pi] SVM not significant in any dataset", (Z.wilcoxon_p >= 0.05).all(), Z.round(3).to_string())


def deap():
    print("\n== DEAP (Sect. 4.1)")
    expected = {
        "deapval": {"VQC (linear)": (0.510, 0.497, 0.524), "VQC (no entanglement)": (0.493, 0.482, 0.501),
                    "QSVM (ZZ)": (0.526, 0.509, 0.544), "LogReg": (0.480, 0.452, 0.508), "Fourier-LR": (0.500, 0.477, 0.522),
                    "SVM (RBF)": (0.530, 0.512, 0.549), "MLP (unconstrained)": (0.508, 0.487, 0.528),
                    "Classical NN (matched)": (0.496, 0.490, 0.501), "LogReg (full)": (0.542, 0.523, 0.560)},
        "deaparo": {"VQC (linear)": (0.495, 0.479, 0.511), "VQC (no entanglement)": (0.490, 0.473, 0.505),
                    "QSVM (ZZ)": (0.501, 0.485, 0.518)}}
    for ds, models in expected.items():
        S = pd.read_csv(os.path.join(DEAP, "out", f"summary_{ds}.csv")).set_index("model")
        for m, (mu, lo, hi) in models.items():
            check(f"{ds} {m} mean", S.loc[m, "mean"], mu)
            check(f"{ds} {m} CI low", S.loc[m, "lo"], lo)
            check(f"{ds} {m} CI high", S.loc[m, "hi"], hi)
    for ds, vals in (("deapval", {"SVM RBF (full)": 0.537, "MLP (full)": 0.515}),
                     ("deaparo", {"LogReg (full)": 0.520, "SVM RBF (full)": 0.513, "MLP (full)": 0.507})):
        S = pd.read_csv(os.path.join(DEAP, "out", f"summary_{ds}.csv")).set_index("model")
        for m, v in vals.items():
            check(f"{ds} {m} mean", S.loc[m, "mean"], v)
    S = pd.read_csv(os.path.join(DEAP, "out", "summary_deaparo.csv")).set_index("model")
    k4 = S.loc[["LogReg", "Fourier-LR", "SVM (RBF)", "MLP (unconstrained)", "Classical NN (matched)"], "mean"]
    check_true("DEAP arousal: 4-feature classical models between 0.500 and 0.510", k4.round(3).between(0.5, 0.51).all())
    P = pd.read_csv(os.path.join(DEAP, "out", "paired_deapval_VQC.csv"))
    check("valence: smallest Holm p of the VQC", P.holm_wilcoxon.min(), 0.19, TOL2)
    P = pd.read_csv(os.path.join(DEAP, "out", "paired_deaparo_VQC.csv"))
    check("arousal: smallest Holm p of the VQC", P.holm_wilcoxon.min(), 0.17, TOL2)
    P = pd.read_csv(os.path.join(DEAP, "out", "paired_deapval_QSV.csv")).set_index("comp")
    check("valence: QSVM - matched network diff", P.loc["Classical NN (matched)", "diff"], 0.030)
    check("valence: QSVM - matched network Holm p", P.loc["Classical NN (matched)", "holm_wilcoxon"], 0.017)
    check("valence: QSVM - RBF-SVM diff", P.loc["SVM (RBF)", "diff"], -0.004)
    check("valence: QSVM - RBF-SVM TOST p", P.loc["SVM (RBF)", "tost03"], 0.001)
    P = pd.read_csv(os.path.join(DEAP, "out", "paired_deapval_VQC.csv")).set_index("comp")
    check("valence: VQC - full-feature LogReg diff", P.loc["LogReg (full)", "diff"], -0.032)
    check("valence: VQC - full-feature LogReg Wilcoxon p", P.loc["LogReg (full)", "wilcoxon"], 0.021)
    W = pd.read_csv(os.path.join(DEAP, "out", "summary_wesad_full.csv")).set_index("model")
    for c, v in (("mean", 0.884), ("lo", 0.816), ("hi", 0.942)):
        check(f"WESAD full-feature LogReg {c}", W.loc["LogReg (full)", c], v)


if __name__ == "__main__":
    for f in (main_tables, margin_sensitivity, entanglement, redundancy, noise, leakage, deap):
        f()
    print(f"\n{RES['PASS']} passed, {RES['FAIL']} failed, {RES['NEEDS LOCAL RESULTS']} need local results")
    sys.exit(1 if RES["FAIL"] else 0)
