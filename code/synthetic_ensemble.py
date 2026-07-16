"""Focused synthetic multiplex ensemble (RC2.7).

Two real graphs from one metropolitan area cannot establish topology-general principles. Here
we generate synthetic two-layer multiplex graphs whose *multiplex-specific* properties -- the
ones the real data cannot vary -- are controlled:

  * inter-layer edge OVERLAP (fraction of social edges that coincide with physical edges),
  * cross-layer DEGREE CORRELATION (via a preferential exponent on physical degree),
  * social-layer SPARSITY (fraction of node pairs that are socially tied),
  * plus size and physical density as secondary sweeps.

The physical layer is a random geometric graph (spatial, inverse-distance weights, like the
LBSN physical proxy). For every configuration we run the capacity-controlled decomposition and
the alignment test and check whether the two robust principles hold:
  (P1) capacity dominates: an unbuffered baseline is much worse than matched-capacity buffered
       policies;
  (P2) alignment: trust-concentrated capacity helps only when routing is aligned to it, and a
       slack-aware uniform buffer is competitive with the trust policy.

Run: python synthetic_ensemble.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
from scipy.stats import spearmanr
import model as M
import stats_paired as SP

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)
EPS = 1e-12
ETA = 0.10          # stress regime so that routing/alignment is not masked by abundant capacity
BUDGET_BETA = 0.8   # scarcer matched buffer (vs 2.5) so placement+routing matter
NT = 30


def make_multiplex(n, r_phys, overlap, gamma, social_frac, seed, n_comm=1):
    """Return (gp, gs) compatible with model.py. gamma>0 concentrates social ties on
    high-physical-degree nodes (positive cross-layer degree correlation); gamma<0 the
    opposite. overlap in [0,1] is the share of social edges drawn from physical edges.
    n_comm>1 introduces COMMUNITY STRUCTURE: nodes are placed in n_comm spatial blobs
    (physical communities) and non-overlap social ties are biased to stay within community."""
    rng = np.random.default_rng(seed)
    if n_comm <= 1:
        pos = rng.random((n, 2)); comm = np.zeros(n, dtype=int)
    else:
        centers = rng.random((n_comm, 2)); comm = rng.integers(0, n_comm, size=n)
        pos = np.clip(centers[comm] + rng.normal(0, 0.10, (n, 2)), 0.0, 1.0)
    gp = nx.Graph()
    for i in range(n):
        gp.add_node(i, pos=(float(pos[i, 0]), float(pos[i, 1])))
    D = np.sqrt(((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1))
    phys_edges = []
    for i in range(n):
        for j in range(i + 1, n):
            if D[i, j] <= r_phys:
                gp.add_edge(i, j, weight=1.0 / (D[i, j] + 0.1)); phys_edges.append((i, j))
    if gp.number_of_edges() == 0:
        return None
    mx = max(d["weight"] for _, _, d in gp.edges(data=True))
    for _, _, d in gp.edges(data=True):
        d["weight"] /= mx
    # social layer
    deg = np.array([gp.degree(i) for i in range(n)], float) + 1.0
    p_node = deg ** gamma; p_node /= p_node.sum()
    m_s = max(1, int(social_frac * n * (n - 1) / 2))
    gs = nx.DiGraph()
    for i in range(n):
        gs.add_node(i, pos=gp.nodes[i]["pos"])
    edges = set()
    tries = 0
    while len(edges) < m_s and tries < 50 * m_s:
        tries += 1
        if phys_edges and rng.random() < overlap:
            a, b = phys_edges[rng.integers(len(phys_edges))]
        else:
            a = int(rng.choice(n, p=p_node))
            if n_comm > 1 and rng.random() < 0.7:      # within-community social bias
                same = np.where(comm == comm[a])[0]
                b = int(rng.choice(same))
            else:
                b = int(rng.choice(n, p=p_node))
            if a == b:
                continue
        e = (min(a, b), max(a, b))
        edges.add(e)
    for a, b in edges:
        gs.add_edge(a, b, weight=1.0); gs.add_edge(b, a, weight=1.0)   # symmetric
    return gp, gs


def eval_config(gp, gs):
    """Return decomposition/alignment CF arrays (paired) at eta=ETA."""
    trust = M.compute_trust(gp, gs, 0.7)
    nodes = list(gp.nodes()); rngp = np.random.default_rng(0)
    k = max(2, int(0.05 * len(nodes)))
    atk = [list(rngp.choice(nodes, k, replace=False)) for _ in range(NT)]
    uni = {nd: 1.0 for nd in nodes}
    v = np.array(list(trust.values()), float); lo, hi = v.min(), v.max()
    trN = {kk: (x - lo) / (hi - lo + EPS) for kk, x in trust.items()}
    def tau(fn, j):
        ws = float(gs[fn][j]["weight"]) if gs.has_edge(fn, j) else 0.0
        return 0.5 * ws + 0.5 * trN[j]
    M.initialize(gp, gs, eta=ETA, beta=BUDGET_BETA); B = M.budget(gp, BUDGET_BETA, trust)
    out = {"nobuf": [], "slack_unif": [], "trust_aligned": [], "trust_misaligned": []}
    for att in atk:
        M.initialize(gp, gs, eta=ETA, beta=0.0)
        out["nobuf"].append(M.simulate(gp, gs, att, "NN", {"phi": 1.0})["CF"])
        M.initialize(gp, gs, eta=ETA, beta=0.0); M.apply_buffer(gp, gs, uni, B)
        out["slack_unif"].append(M.simulate(gp, gs, att, "SLACK", {"phi": 1.0, "alpha": 1.0})["CF"])
        M.initialize(gp, gs, eta=ETA, beta=0.0); M.apply_buffer(gp, gs, trust, B)
        out["trust_aligned"].append(M.simulate_kernel(
            gp, gs, att, lambda fn, j, wp, sl: wp * (sl + EPS) * ((tau(fn, j) + EPS) ** 0.25))["CF"])
        M.initialize(gp, gs, eta=ETA, beta=0.0); M.apply_buffer(gp, gs, trust, B)
        # misaligned: capacity concentrated on high trust, but route toward LOW trust
        out["trust_misaligned"].append(M.simulate_kernel(
            gp, gs, att, lambda fn, j, wp, sl: wp * (sl + EPS) * ((1.0 - trN[j] + EPS) ** 0.25))["CF"])
    return {kk: np.array(vv) for kk, vv in out.items()}


def achieved_props(gp, gs):
    phys = set(tuple(sorted(e)) for e in gp.edges())
    soc = set(tuple(sorted(e)) for e in gs.edges())
    overlap = len(phys & soc) / max(len(soc), 1)
    dp = np.array([gp.degree(i) for i in gp.nodes()], float)
    ds = np.array([gs.degree(i) for i in gp.nodes()], float)  # DiGraph deg = in+out
    corr = spearmanr(dp, ds).correlation if ds.std() > 0 else 0.0
    isolates = sum(1 for i in gp.nodes() if gs.degree(i) == 0) / gp.number_of_nodes()
    return overlap, (corr if corr == corr else 0.0), isolates


def main():
    configs = []
    base = dict(n=120, r_phys=0.16, overlap=0.5, gamma=0.0, social_frac=0.05)
    sweeps = {
        "overlap": [0.1, 0.3, 0.6, 0.9],
        "gamma": [-1.5, 0.0, 1.5, 3.0],
        "social_frac": [0.02, 0.05, 0.15, 0.30],
        "n_comm": [1, 2, 4, 8],
        "n": [80, 120, 180],
        "r_phys": [0.12, 0.16, 0.22],
    }
    rows = []
    p1_hits = align_hits = slack_hits = total = 0
    for dim, vals in sweeps.items():
        for val in vals:
            for seed in (1, 2, 3):
                cfg = dict(base); cfg[dim] = val
                built = make_multiplex(seed=seed, **cfg)
                if built is None:
                    continue
                gp, gs = built
                if gs.number_of_edges() == 0:
                    continue
                res = eval_config(gp, gs)
                ov, corr, iso = achieved_props(gp, gs)
                nobuf = res["nobuf"].mean(); slack = res["slack_unif"].mean()
                ta = res["trust_aligned"].mean(); tm = res["trust_misaligned"].mean()
                p1 = nobuf > slack + 0.05      # capacity dominates
                align = tm > ta + 0.02         # misaligned worse than aligned (alignment matters)
                slackcomp = slack <= ta + 0.05  # slack-aware uniform competitive with trust
                p1_hits += p1; align_hits += align; slack_hits += slackcomp; total += 1
                rows.append((dim, val, seed, gp.number_of_nodes(), gp.number_of_edges(),
                             gs.number_of_edges() // 2, ov, corr, iso, nobuf, slack, ta, tm,
                             p1, align, slackcomp))
    print(f"synthetic multiplex ensemble: {total} configs (eta={ETA}, budget beta={BUDGET_BETA})")
    print(f"  P1 capacity-dominates:            {p1_hits}/{total} ({100*p1_hits/total:.0f}%)")
    print(f"  alignment matters (misalign worse): {align_hits}/{total} ({100*align_hits/total:.0f}%)")
    print(f"  slack-aware competitive with trust: {slack_hits}/{total} ({100*slack_hits/total:.0f}%)")
    print("  dim/val (mean over seeds): achieved[overlap,corr,iso]  CF[nobuf,slack,tAlign,tMisalign]  P1 align slackcomp")
    agg = {}
    for r in rows:
        agg.setdefault((r[0], r[1]), []).append(r)
    for (dim, val), rs in agg.items():
        a = np.array([[x[6], x[7], x[8], x[9], x[10], x[11], x[12], x[13], x[14], x[15]] for x in rs], float).mean(0)
        print(f"  {dim:11s}={val:<5}: ov={a[0]:.2f} corr={a[1]:+.2f} iso={a[2]:.2f} | "
              f"nobuf={a[3]:.2f} slack={a[4]:.2f} tAlign={a[5]:.2f} tMis={a[6]:.2f} | "
              f"P1={a[7]:.0%} align={a[8]:.0%} slackcomp={a[9]:.0%}")

    # figure: for the three multiplex-specific sweeps, CF vs dimension
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for k, dim in enumerate(["overlap", "gamma", "social_frac"]):
        xs = sweeps[dim]
        nb = [np.mean([x[9] for x in agg[(dim, v)]]) for v in xs]
        sl = [np.mean([x[10] for x in agg[(dim, v)]]) for v in xs]
        ta = [np.mean([x[11] for x in agg[(dim, v)]]) for v in xs]
        tm = [np.mean([x[12] for x in agg[(dim, v)]]) for v in xs]
        ax[k].plot(xs, nb, "o-", color="#888", label="NN, no buffer")
        ax[k].plot(xs, sl, "s-", color="#2ca02c", label="Slack + uniform")
        ax[k].plot(xs, ta, "D-", color="#d62728", label="Trust concentrated + aligned")
        ax[k].plot(xs, tm, "x--", color="#9467bd", label="Trust concentrated + misaligned")
        ax[k].set_xlabel({"overlap": "inter-layer overlap", "gamma": "degree-corr exponent",
                          "social_frac": "social sparsity (edge frac)"}[dim])
        ax[k].set_ylabel(r"$CF\_Size$"); ax[k].grid(alpha=.3)
    ax[0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "synthetic_ensemble.png"), dpi=200); plt.close()


if __name__ == "__main__":
    main()
