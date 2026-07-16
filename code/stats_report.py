"""Paired statistical analysis for the headline claims (RC1.4 / RC2.3).

Because every method is evaluated on the SAME disruption realizations, comparisons are
paired. This script reports, for both datasets:
  * paired bootstrap CIs + paired permutation tests for the decomposition/alignment claims;
  * paired TOST equivalence (margin Delta=0.03 in CF_Size) for every "A matches B" claim;
  * the matched-capacity random buffer averaged over K independent buffer allocations;
  * the critical attack size p_c by linear interpolation with a bootstrap CI (random attack)
    and deterministic interpolation (targeted attacks).
Run: python stats_report.py [dataset ...]
"""
import sys
import random
import numpy as np
import networkx as nx
import model as M
import stats_paired as SP

DATASETS = ["gowalla", "brightkite"]
EPS = 1e-12
MARGIN = 0.03
ETA_OP = 0.15
NT = 50


def attacks(gp, frac=0.05, ntrial=NT, seed=42):
    random.seed(seed)
    nodes = list(gp.nodes())
    k = max(2, int(frac * len(nodes)))
    return [random.sample(nodes, k) for _ in range(ntrial)]


def _scores(gp, gs, trust):
    deg = {n: float(gp.degree(n)) for n in gp.nodes()}
    pr = M.physical_pagerank(gp)
    def nrm(d):
        v = np.array(list(d.values()), float); lo, hi = v.min(), v.max()
        return {k: (x - lo) / (hi - lo + EPS) for k, x in d.items()}
    return deg, pr, nrm(deg), nrm(pr)


def decomposition_alignment_arrays(gp, gs, trust, eta, atk):
    """Return per-realization CF arrays for the decomposition + alignment methods, all on
    the shared attack list `atk` (paired)."""
    deg, pr, degN, prN = _scores(gp, gs, trust)
    uni = {n: 1.0 for n in gp.nodes()}
    def tau(fn, j):
        ws = float(gs[fn][j]["weight"]) if gs.has_edge(fn, j) else 0.0
        return 0.5 * ws + 0.5 * float(gs.nodes[j].get("T_i", 0.0))
    kernels = {
        "trust_align": (dict(trust), lambda fn, j, wp, sl: wp * (sl + EPS) * ((tau(fn, j) + EPS) ** 0.25)),
        "deg_align":   (deg, lambda fn, j, wp, sl: wp * (sl + EPS) * ((degN[j] + EPS) ** 0.25)),
        "pr_align":    (pr, lambda fn, j, wp, sl: wp * (sl + EPS) * ((prN[j] + EPS) ** 0.25)),
    }
    M.initialize(gp, gs, eta=eta, beta=2.5)
    B = M.budget(gp, 2.5, trust)
    out = {k: [] for k in ["NN_nobuf", "NN_unifbuf", "SLACK_unifbuf", "SA_full",
                           "trust_align", "deg_align", "pr_align"]}
    for att in atk:
        M.initialize(gp, gs, eta=eta, beta=0.0)
        out["NN_nobuf"].append(M.simulate(gp, gs, att, "NN", {"phi": 1.0})["CF"])
        M.initialize(gp, gs, eta=eta, beta=0.0); M.apply_buffer(gp, gs, uni, B)
        out["NN_unifbuf"].append(M.simulate(gp, gs, att, "NN", {"phi": 1.0})["CF"])
        M.initialize(gp, gs, eta=eta, beta=0.0); M.apply_buffer(gp, gs, uni, B)
        out["SLACK_unifbuf"].append(M.simulate(gp, gs, att, "SLACK", {"phi": 1.0, "alpha": 1.0})["CF"])
        M.initialize(gp, gs, eta=eta, beta=0.0); M.apply_buffer(gp, gs, trust, B)
        out["SA_full"].append(M.simulate(gp, gs, att, "SA", {"phi": 1.0, "theta": 0.25})["CF"])
        for k, (sc, ker) in kernels.items():
            M.initialize(gp, gs, eta=eta, beta=0.0); M.apply_buffer(gp, gs, sc, B)
            out[k].append(M.simulate_kernel(gp, gs, att, ker)["CF"])
    return {k: np.array(v) for k, v in out.items()}


def _fmt(cmp):
    d = cmp
    sig = "SIG" if d["significant"] else "ns "
    eq = "EQUIV" if d["tost_equivalent"] else "not-equiv"
    return (f"muA={d['mean_a']:.3f} muB={d['mean_b']:.3f} diff={d['diff']:+.3f} "
            f"CI[{d['diff_ci'][0]:+.3f},{d['diff_ci'][1]:+.3f}] {sig} "
            f"perm_p={d['perm_p']:.4f} TOST={eq}(p={d['tost_p']:.3f})")


def paired_claims(ds):
    gp, gs = M.load_graphs(ds); trust = M.compute_trust(gp, gs)
    atk = attacks(gp)
    A = decomposition_alignment_arrays(gp, gs, trust, ETA_OP, atk)
    print(f"\n===== {ds.upper()} : paired comparisons at eta={ETA_OP}, {NT} paired trials, margin={MARGIN} =====")
    print("[capacity dominates]  NN_nobuf vs SLACK_unifbuf :", _fmt(SP.compare(A["NN_nobuf"], A["SLACK_unifbuf"], MARGIN)))
    print("[capacity dominates]  NN_nobuf vs SA_full       :", _fmt(SP.compare(A["NN_nobuf"], A["SA_full"], MARGIN)))
    print("[SA matches slack]    SA_full vs SLACK_unifbuf  :", _fmt(SP.compare(A["SA_full"], A["SLACK_unifbuf"], MARGIN)))
    print("[trust not unique]    trust_align vs deg_align  :", _fmt(SP.compare(A["trust_align"], A["deg_align"], MARGIN)))
    print("[trust not unique]    trust_align vs pr_align   :", _fmt(SP.compare(A["trust_align"], A["pr_align"], MARGIN)))
    # zone-wide sign check for the SA-matches-slack claim
    zone = [0.10, 0.12, 0.13, 0.14, 0.15, 0.16, 0.18]
    print(f"  zone check (SA_full - SLACK_unifbuf, paired diff & 95% CI across eta):")
    for eta in zone:
        Az = decomposition_alignment_arrays(gp, gs, trust, eta, atk)
        diff, ciq = SP.paired_bootstrap_ci(Az["SA_full"], Az["SLACK_unifbuf"])
        tost = SP.tost_equivalence(Az["SA_full"], Az["SLACK_unifbuf"], MARGIN)
        print(f"    eta={eta:.2f}: diff={diff:+.3f} CI[{ciq[0]:+.3f},{ciq[1]:+.3f}] "
              f"{'EQUIV' if tost['equivalent'] else 'not-equiv'}")


def random_buffer_multi(ds, n_alloc=20):
    """Matched-capacity random buffer averaged over n_alloc INDEPENDENT buffer allocations
    (each averaged over the 50 shared attacks). Reports mean + bootstrap CI over the pooled
    per-(alloc,attack) outcomes, vs the single-allocation value used before."""
    gp, gs = M.load_graphs(ds); trust = M.compute_trust(gp, gs)
    nodes = list(gp.nodes()); atk = attacks(gp)
    M.initialize(gp, gs, eta=0.15, beta=2.5); B = M.budget(gp, 2.5, trust)
    per_alloc_means = []
    pooled = []
    for a in range(n_alloc):
        rng = random.Random(1000 + a)
        rnd = {n: rng.random() for n in nodes}
        cf = []
        for att in atk:
            M.initialize(gp, gs, eta=0.15, beta=0.0); M.apply_buffer(gp, gs, rnd, B)
            cf.append(M.simulate(gp, gs, att, "NN", {"phi": 1.0})["CF"])
        per_alloc_means.append(np.mean(cf)); pooled.extend(cf)
    pooled = np.array(pooled)
    m, cip = SP.mean_ci(pooled)
    print(f"\n[{ds}] random buffer over {n_alloc} allocations x {NT} attacks: "
          f"mean={m:.3f} CI[{cip[0]:.3f},{cip[1]:.3f}] | "
          f"per-allocation mean range=[{min(per_alloc_means):.3f},{max(per_alloc_means):.3f}] "
          f"(single-allocation std={np.std(per_alloc_means):.4f})")


def critical_threshold(ds):
    """Interpolated p_c with a bootstrap CI for random attacks (30 trials) and deterministic
    interpolation for the static targeted attacks."""
    gp, gs = M.load_graphs(ds); trust = M.compute_trust(gp, gs)
    nodes = list(gp.nodes()); N = len(nodes)
    deg_rank = [n for n, _ in sorted(gp.degree(), key=lambda x: x[1], reverse=True)]
    h = gp.copy()
    for u, v, d in h.edges(data=True):
        d["_c"] = 1.0 / max(float(d.get("weight", 0.0)), EPS)
    btw = nx.betweenness_centrality(h, weight="_c")
    bet_rank = [n for n, _ in sorted(btw.items(), key=lambda x: x[1], reverse=True)]
    tr_rank = [n for n, _ in sorted(trust.items(), key=lambda x: x[1], reverse=True)]
    ps = np.unique(np.round(np.concatenate([np.arange(.01, .11, .01), np.arange(.11, .26, .02)]), 2))
    par = dict(phi=1.0, theta=0.25)
    rnd_curves = np.zeros((30, len(ps)))
    dg = np.zeros(len(ps)); be = np.zeros(len(ps)); tr = np.zeros(len(ps))
    for i, p in enumerate(ps):
        k = max(1, int(p * N))
        random.seed(42)
        for t in range(30):
            M.initialize(gp, gs, eta=0.15, beta=2.5)
            rnd_curves[t, i] = M.simulate(gp, gs, random.sample(nodes, k), "SA", par)["CF"]
        for rank, arr in [(deg_rank, dg), (bet_rank, be), (tr_rank, tr)]:
            M.initialize(gp, gs, eta=0.15, beta=2.5)
            arr[i] = M.simulate(gp, gs, rank[:k], "SA", par)["CF"]
    print(f"\n[{ds}] critical attack size p_c (linear interpolation; collapse threshold CF>=0.5 and >=0.9):")
    for thr in (0.5, 0.9):
        pc_r, ci_r = SP.interp_threshold(ps, rnd_curves, thr)
        pc_d, _ = SP.interp_threshold(ps, dg[None, :], thr)
        pc_b, _ = SP.interp_threshold(ps, be[None, :], thr)
        pc_t, _ = SP.interp_threshold(ps, tr[None, :], thr)
        print(f"  thr={thr}: random p_c={pc_r:.3f} CI[{ci_r[0]:.3f},{ci_r[1]:.3f}] (30 trials) | "
              f"degree={pc_d:.3f} betw={pc_b:.3f} trust={pc_t:.3f} (deterministic, static rankings)")


if __name__ == "__main__":
    sel = sys.argv[1:] or DATASETS
    for ds in sel:
        paired_claims(ds)
        random_buffer_multi(ds)
        critical_threshold(ds)
