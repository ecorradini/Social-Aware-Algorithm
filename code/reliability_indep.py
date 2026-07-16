"""Independent-reliability redesign of the conditional-value experiment (RC1.5 / RC2.4).

The submitted Section 4.5 tied acceptance to the SAME trust score used for routing
(rho_j = rmin + (1-rmin) T_j), so an advantage of trust-routing was built in. Here we make
reliability an INDEPENDENT latent node variable r_j and vary its correlation with the
structural signal:

  * r_j is drawn with a Gaussian copula so that its rank-correlation with the multiplex
    trust T_j equals a target rho in {0.0, 0.3, 0.6, 0.9} (rho=0 => structural friendship
    carries no reliability information);
  * ACCEPTANCE uses the TRUE reliability: a redistributed amount is accepted at rate
    rho_acc = rmin + (1-rmin) r_j, the rest is lost;
  * ROUTING policies see only what they are allowed to: structural trust T_j, a NOISY
    estimate r_hat_j = clip(r_j + N(0,sigma)), an ORACLE (true r_j), or a non-relational
    signal (slack only). Capacity is a matched uniform buffer, so the only thing that varies
    is the routing signal -> this isolates the decision value of relational information.

Reported metric: Surviving Load Ratio (SLR). Run: python reliability_indep.py [dataset ...]
"""
import os
import sys
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm, rankdata, spearmanr
import model as M
import stats_paired as SP

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)
DATASETS = ["gowalla", "brightkite"]
EPS = 1e-12
# Generous capacity (eta=1.5) so ACCEPTANCE, not secondary cascade, is the binding loss
# channel -- this deliberately isolates the decision value of the reliability signal (at
# the cost of modest effect sizes). rmin=0.0 lets acceptance span the full [0,1] range;
# theta=1 makes routing steer meaningfully; a 20% attack forces substantial redistribution.
ETA = 1.5
FRAC = 0.20
NT = 50
THETA = 1.0
RMIN = 0.0
CORRS = [0.0, 0.3, 0.6, 0.9]
SIGMAS = [0.0, 0.1, 0.2, 0.4]
RMINS = [0.0, 0.25, 0.5, 0.75, 0.95]   # minimum-acceptance sweep (rmin->1 removes the reliability channel)


def _mm(d):
    v = np.array(list(d.values()), float); lo, hi = v.min(), v.max()
    return {k: (x - lo) / (hi - lo + EPS) for k, x in d.items()}


def latent_reliability(trust, rho, seed):
    """Draw a latent reliability r_j (uniform marginal on [0,1]) whose rank correlation with
    the trust score is approximately rho, via a Gaussian copula on the trust ranks."""
    keys = list(trust)
    t = np.array([trust[k] for k in keys], float)
    n = len(t)
    u_t = (rankdata(t) - 0.5) / n                 # trust rank -> uniform
    z_t = norm.ppf(np.clip(u_t, 1e-4, 1 - 1e-4))
    rng = np.random.default_rng(seed)
    z_r = rho * z_t + np.sqrt(max(1 - rho * rho, 0.0)) * rng.standard_normal(n)
    r = norm.cdf(z_r)                             # uniform marginal, correlated with trust
    return dict(zip(keys, r))


def cascade_rel(gp, gs, attacked, routing, rel, rmin):
    """Cascade with acceptance rho_acc = rmin + (1-rmin) rel[j] applied to delivered load."""
    active = set(gp.nodes())
    loads = {n: float(gp.nodes[n]["L_t"]) for n in active}
    cap = {n: float(gp.nodes[n]["C_i_star"]) for n in active}
    load0 = sum(loads.values()); lost = 0.0
    failed = (set(attacked) & active) | {n for n in active if loads[n] > cap[n]}
    while failed:
        failed &= active
        if not failed:
            break
        surv = active - failed
        newl = dict(loads); inc = {n: 0.0 for n in surv}
        for fn in failed:
            ld = float(loads.get(fn, 0.0)); newl[fn] = 0.0
            if ld <= 0:
                continue
            nb = [n for n in gp.neighbors(fn) if n in surv]
            if not nb:
                lost += ld; continue
            tw = {}; den = 0.0
            for j in nb:
                wp = float(gp[fn][j].get("weight", 0.0)); sl = max(cap[j] - loads[j], 0.0)
                w = routing(fn, j, wp, sl); tw[j] = w; den += w
            for j in nb:
                d = ld / len(nb) if den <= 0 else ld * tw[j] / den
                rho = rmin + (1.0 - rmin) * float(rel[j])
                inc[j] += d * rho; lost += d * (1.0 - rho)
        for j, a in inc.items():
            newl[j] += a
        active = surv; loads = newl
        failed = {j for j in active if loads[j] > cap[j]}
    return 1.0 - lost / load0 if load0 > 0 else 1.0


def _policies(gp, gs, trust, rhat, rtrue):
    trN, rhatN, rN = _mm(dict(trust)), _mm(rhat), _mm(rtrue)
    deg = _mm({n: float(gp.degree(n)) for n in gp.nodes()})
    return {
        "non-relational": lambda fn, j, wp, sl: wp * (sl + EPS),
        "degree":         lambda fn, j, wp, sl: wp * (sl + EPS) * ((deg[j] + EPS) ** THETA),
        "structural-trust": lambda fn, j, wp, sl: wp * (sl + EPS) * ((trN[j] + EPS) ** THETA),
        "estimated-reliability": lambda fn, j, wp, sl: wp * (sl + EPS) * ((rhatN[j] + EPS) ** THETA),
        "oracle-reliability": lambda fn, j, wp, sl: wp * (sl + EPS) * ((rN[j] + EPS) ** THETA),
    }


def run(ds):
    gp, gs = M.load_graphs(ds); trust = M.compute_trust(gp, gs)
    nodes = list(gp.nodes()); random.seed(42); k = max(2, int(FRAC * len(nodes)))
    atk = [random.sample(nodes, k) for _ in range(NT)]
    uni = {n: 1.0 for n in nodes}
    M.initialize(gp, gs, eta=ETA, beta=2.5); B = M.budget(gp, 2.5, trust)

    def eval_policies(rho, sigma, rmin=RMIN, seed=0):
        rtrue = latent_reliability(trust, rho, seed=1000 + int(100 * rho) + seed)
        rng = np.random.default_rng(2000 + int(100 * sigma))
        rhat = {n: float(np.clip(rtrue[n] + rng.normal(0, sigma), 0, 1)) for n in nodes}
        pol = _policies(gp, gs, trust, rhat, rtrue)
        acc = {p: [] for p in pol}
        for att in atk:
            for p, ker in pol.items():
                M.initialize(gp, gs, eta=ETA, beta=0.0); M.apply_buffer(gp, gs, uni, B)
                acc[p].append(cascade_rel(gp, gs, att, ker, rtrue, rmin))
        sp = spearmanr([trust[n] for n in nodes], [rtrue[n] for n in nodes]).correlation
        return {p: np.array(v) for p, v in acc.items()}, sp

    print(f"\n===== {ds.upper()} independent-reliability (eta={ETA}, {NT} trials, rmin={RMIN}, theta={THETA}) =====")
    print(f"panel A: SLR vs corr(T,r) at sigma=0.1")
    curvesA = {p: [] for p in ["non-relational", "degree", "structural-trust",
                               "estimated-reliability", "oracle-reliability"]}
    sp_ach = []
    for rho in CORRS:
        res, sp = eval_policies(rho, 0.1); sp_ach.append(sp)
        print(f"  rho_target={rho} (spearman achieved={sp:+.2f}): " +
              " ".join(f"{p[:11]}={res[p].mean():.3f}" for p in curvesA))
        for p in curvesA:
            curvesA[p].append(res[p].mean())
    # decision value of structural trust vs non-relational, at each corr (paired)
    print("  paired: structural-trust vs non-relational (SLR diff & 95% CI):")
    for rho in CORRS:
        res, _ = eval_policies(rho, 0.1)
        diff, ciq = SP.paired_bootstrap_ci(res["structural-trust"], res["non-relational"])
        print(f"    rho={rho}: diff={diff:+.3f} CI[{ciq[0]:+.3f},{ciq[1]:+.3f}] "
              f"{'VALUE' if ciq[0] > 0 else 'no-value'}")

    print(f"panel B: SLR vs estimate noise sigma at corr=0.6")
    curvesB = {p: [] for p in curvesA}
    for sig in SIGMAS:
        res, _ = eval_policies(0.6, sig)
        print(f"  sigma={sig}: " + " ".join(f"{p[:11]}={res[p].mean():.3f}" for p in curvesB))
        for p in curvesB:
            curvesB[p].append(res[p].mean())

    print(f"panel C: SLR vs minimum acceptance rmin at corr=0.6, sigma=0.1 (rmin->1 removes the reliability channel)")
    curvesC = {p: [] for p in curvesA}
    for rm in RMINS:
        res, _ = eval_policies(0.6, 0.1, rmin=rm)
        print(f"  rmin={rm}: " + " ".join(f"{p[:11]}={res[p].mean():.3f}" for p in curvesC))
        for p in curvesC:
            curvesC[p].append(res[p].mean())

    sty = {"non-relational": ("#1f77b4", "o"), "degree": ("#8c564b", "v"),
           "structural-trust": ("#d62728", "D"), "estimated-reliability": ("#2ca02c", "s"),
           "oracle-reliability": ("#9467bd", "^")}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    for p, (c, mk) in sty.items():
        ax[0].plot(sp_ach, curvesA[p], marker=mk, color=c, lw=2, label=p)
    ax[0].set_xlabel(r"achieved corr($T$, reliability)"); ax[0].set_ylabel("Surviving Load Ratio")
    ax[0].set_title(r"(a) SLR vs correlation ($\sigma=0.1$, $r_{\min}=0$)"); ax[0].grid(alpha=.3); ax[0].legend(fontsize=7)
    for p, (c, mk) in sty.items():
        ax[1].plot(SIGMAS, curvesB[p], marker=mk, color=c, lw=2, label=p)
    ax[1].set_xlabel(r"reliability-estimate noise $\sigma$"); ax[1].set_ylabel("Surviving Load Ratio")
    ax[1].set_title(r"(b) SLR vs estimate noise (corr$=0.6$)"); ax[1].grid(alpha=.3)
    for p, (c, mk) in sty.items():
        ax[2].plot(RMINS, curvesC[p], marker=mk, color=c, lw=2, label=p)
    ax[2].set_xlabel(r"minimum acceptance $r_{\min}$"); ax[2].set_ylabel("Surviving Load Ratio")
    ax[2].set_title(r"(c) SLR vs min. acceptance (corr$=0.6$)"); ax[2].grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, f"reliability_{ds}.png"), dpi=200); plt.close()


if __name__ == "__main__":
    sel = sys.argv[1:] or DATASETS
    for ds in sel:
        run(ds)
