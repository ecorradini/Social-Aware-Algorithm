"""Replication of the independent-reliability experiment (Section 4.5) over K independent
realizations of the latent reliability field and of its noisy estimate (Round 3, RC1).

The reference experiment (reliability_indep.py, Fig. 5) uses one realization of the latent
reliability r_j and one realization of the estimation noise per condition. Here, for every
condition of panel (a) (rho sweep at sigma = 0.1) and panel (b) (sigma sweep at rho = 0.6),
K further realizations of r_j and of the noise are drawn from seeds disjoint from the reference
ones, and every realization is evaluated on the SAME 50 shared attack sets, so that all
within-realization contrasts remain paired. We report, across realizations, the mean, standard
deviation and range of every policy's mean SLR, of the paired structural-trust-vs-non-relational
gain (with its per-realization paired bootstrap CI), of the achieved Spearman correlation, and
the number of realizations in which each qualitative statement of Section 4.5 holds.

Run: python reliability_realizations.py [dataset ...]
"""
import sys
import random
import numpy as np
from scipy.stats import spearmanr
import model as M
import reliability_indep as R
import stats_paired as SP

K = 20
POL = ["non-relational", "degree", "structural-trust", "estimated-reliability", "oracle-reliability"]
DATASETS = ["gowalla", "brightkite"]


def run(ds):
    gp, gs = M.load_graphs(ds); trust = M.compute_trust(gp, gs)
    nodes = list(gp.nodes()); random.seed(42); k = max(2, int(R.FRAC * len(nodes)))
    atk = [random.sample(nodes, k) for _ in range(R.NT)]          # same shared attacks as Fig. 5
    uni = {n: 1.0 for n in nodes}
    M.initialize(gp, gs, eta=R.ETA, beta=2.5); B = M.budget(gp, 2.5, trust)
    tvec = [trust[n] for n in nodes]

    def evaluate(rho, sigma, rseed, nseed):
        rtrue = R.latent_reliability(trust, rho, seed=rseed)
        rng = np.random.default_rng(nseed)
        rhat = {n: float(np.clip(rtrue[n] + rng.normal(0, sigma), 0, 1)) for n in nodes}
        pol = R._policies(gp, gs, trust, rhat, rtrue)
        acc = {p: [] for p in pol}
        for att in atk:
            for p, ker in pol.items():
                M.initialize(gp, gs, eta=R.ETA, beta=0.0); M.apply_buffer(gp, gs, uni, B)
                acc[p].append(R.cascade_rel(gp, gs, att, ker, rtrue, R.RMIN))
        acc = {p: np.array(v) for p, v in acc.items()}
        sp = spearmanr(tvec, [rtrue[n] for n in nodes]).correlation
        return acc, sp

    def summarize(label, vals):
        v = np.array(vals, float)
        return f"{label}: mean={v.mean():+.4f} sd={v.std(ddof=1):.4f} range=[{v.min():+.4f},{v.max():+.4f}]"

    print(f"\n===== {ds.upper()} : {K} independent realizations per condition "
          f"(eta={R.ETA}, theta={R.THETA}, rmin={R.RMIN}, {R.NT} shared attacks, seeds disjoint from Fig. 5) =====")

    # ---------------- panel (a): SLR vs corr(T, r) at sigma = 0.1 ----------------
    print("panel (a): rho sweep at sigma=0.1")
    A = {}     # rho -> list over realizations of dict(means per policy, gain, ci, spearman)
    for rho in R.CORRS:
        A[rho] = []
        for kk in range(K):
            acc, sp = evaluate(rho, 0.1, rseed=50000 + 1000 * kk + int(100 * rho),
                               nseed=60000 + 1000 * kk + 10)
            gain, ci = SP.paired_bootstrap_ci(acc["structural-trust"], acc["non-relational"])
            A[rho].append(dict(means={p: acc[p].mean() for p in POL}, gain=gain, ci=ci, sp=sp))
        print(f"  rho_target={rho}:")
        print("    " + summarize("achieved Spearman", [r["sp"] for r in A[rho]]))
        for p in POL:
            print("    " + summarize(f"SLR {p:22s}", [r["means"][p] for r in A[rho]]))
        print("    " + summarize("paired gain structural-vs-non-relational", [r["gain"] for r in A[rho]]))
        n_pos = sum(1 for r in A[rho] if r["ci"][0] > 0)
        n_nonpos = sum(1 for r in A[rho] if r["ci"][1] <= 0)
        print(f"    realizations with paired CI > 0 (value): {n_pos}/{K}; with CI <= 0 (no positive value): {n_nonpos}/{K}")
        spread = [max(r["means"][p] for p in POL[2:]) - min(r["means"][p] for p in POL[2:]) for r in A[rho]]
        so = [r["means"]["structural-trust"] - r["means"]["oracle-reliability"] for r in A[rho]]
        eo = [r["means"]["estimated-reliability"] - r["means"]["oracle-reliability"] for r in A[rho]]
        print("    " + summarize("spread structural/estimated/oracle", spread))
        print("    " + summarize("structural - oracle", so))
        print("    " + summarize("estimated - oracle", eo))
    mono = sum(1 for kk in range(K)
               if all(A[R.CORRS[i]][kk]["gain"] <= A[R.CORRS[i + 1]][kk]["gain"] for i in range(len(R.CORRS) - 1)))
    strict = sum(1 for kk in range(K)
                 if A[0.0][kk]["gain"] < A[0.6][kk]["gain"] < A[0.9][kk]["gain"])
    print(f"  gain non-decreasing over all four rho levels: {mono}/{K}; gain(0) < gain(0.6) < gain(0.9): {strict}/{K}")
    ceiling = sum(1 for kk in range(K)
                  if A[0.9][kk]["means"]["oracle-reliability"] >= A[0.9][kk]["means"]["non-relational"]
                  and A[0.9][kk]["means"]["estimated-reliability"] >= A[0.9][kk]["means"]["non-relational"])
    print(f"  at rho=0.9, oracle and estimated both above the non-relational baseline: {ceiling}/{K}")

    # ---------------- panel (b): SLR vs estimate noise sigma at rho = 0.6 ----------------
    print("panel (b): sigma sweep at rho=0.6")
    Bm = {}
    for sig in R.SIGMAS:
        Bm[sig] = []
        for kk in range(K):
            acc, sp = evaluate(0.6, sig, rseed=50000 + 1000 * kk + 60,
                               nseed=60000 + 1000 * kk + int(100 * sig))
            Bm[sig].append({p: acc[p].mean() for p in POL})
        print(f"  sigma={sig}:")
        for p in POL:
            print("    " + summarize(f"SLR {p:22s}", [m[p] for m in Bm[sig]]))
    nonincr = sum(1 for kk in range(K)
                  if all(Bm[R.SIGMAS[i]][kk]["estimated-reliability"] >= Bm[R.SIGMAS[i + 1]][kk]["estimated-reliability"] - 1e-12
                         for i in range(len(R.SIGMAS) - 1)))
    frac = [(Bm[0.1][kk]["estimated-reliability"] - Bm[0.1][kk]["non-relational"]) /
            max(Bm[0.1][kk]["oracle-reliability"] - Bm[0.1][kk]["non-relational"], 1e-12) for kk in range(K)]
    above = sum(1 for kk in range(K) if Bm[0.4][kk]["estimated-reliability"] >= Bm[0.4][kk]["structural-trust"])
    end_drop = sum(1 for kk in range(K) if Bm[0.4][kk]["estimated-reliability"] < Bm[0.0][kk]["estimated-reliability"])
    max_rev = max(max(Bm[R.SIGMAS[i + 1]][kk]["estimated-reliability"] - Bm[R.SIGMAS[i]][kk]["estimated-reliability"]
                      for i in range(len(R.SIGMAS) - 1)) for kk in range(K))
    print(f"  estimated-reliability SLR non-increasing in sigma: {nonincr}/{K}; "
          f"SLR(sigma=0.4) < SLR(sigma=0): {end_drop}/{K}; largest local reversal = {max(max_rev, 0.0):+.4f}")
    print("  " + summarize("share of the oracle gain captured by the noisy estimate at sigma=0.1", frac))
    print(f"  noisy estimate (sigma=0.4) still at or above structural trust: {above}/{K}")


if __name__ == "__main__":
    for ds in (sys.argv[1:] or DATASETS):
        run(ds)
