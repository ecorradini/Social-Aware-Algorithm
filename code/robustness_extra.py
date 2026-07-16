"""Robustness checks for the relational signal and the attack model (RC1.3 / RC2.5 / RC2.6).

(1) Centrality robustness. Our operator is PageRank on a convex mixture of the two layers'
    transition matrices ("layer-mixture PageRank"). We check that the results do not hinge on
    this particular construction by recomputing the relational signal with a genuine
    multilayer centrality -- eigenvector VERSATILITY from the supra-adjacency matrix
    (De Domenico et al., versatile nodes) -- and reporting (a) its Spearman rank correlation
    with the layer-mixture score and (b) that the capacity-decomposition conclusions are
    unchanged when the versatility signal drives the buffer and the routing.

(2) Attack model. The targeted attacks in the paper use STATIC rankings on the pristine graph.
    We additionally implement an ADAPTIVE degree attack (recompute degrees after each removal)
    and show the cascade conclusions are unchanged.

Run: python robustness_extra.py [dataset ...]
"""
import sys
import random
import numpy as np
import networkx as nx
from scipy.stats import spearmanr
import model as M
import stats_paired as SP

DATASETS = ["gowalla", "brightkite"]
EPS = 1e-12
ETA = 0.15
NT = 50


def versatility(gp, gs, omega=1.0):
    """Eigenvector versatility: leading eigenvector of the supra-adjacency matrix
    (physical and social intra-layer blocks + omega inter-layer coupling), aggregated per
    node across layers. A genuine multilayer centrality, distinct from the layer-mixture
    PageRank."""
    nodes = list(gp.nodes()); n = len(nodes)
    AP = nx.to_numpy_array(gp, nodelist=nodes, weight="weight")
    AS = nx.to_numpy_array(gs, nodelist=nodes, weight="weight")
    S = np.zeros((2 * n, 2 * n))
    S[:n, :n] = AP; S[n:, n:] = AS
    S[:n, n:] = omega * np.eye(n); S[n:, :n] = omega * np.eye(n)
    vals, vecs = np.linalg.eig(S)
    lead = np.abs(vecs[:, int(np.argmax(vals.real))].real)
    vers = lead[:n] + lead[n:]
    lo, hi = vers.min(), vers.max()
    return {nodes[i]: float((vers[i] - lo) / (hi - lo + EPS)) for i in range(n)}


def _decomp_with_signal(gp, gs, signal, atk):
    """capacity-decomposition CF arrays using an arbitrary relational `signal` (dict) for the
    trust buffer and trust-guided routing."""
    uni = {n: 1.0 for n in gp.nodes()}
    v = np.array(list(signal.values()), float); lo, hi = v.min(), v.max()
    sN = {k: (x - lo) / (hi - lo + EPS) for k, x in signal.items()}
    def tau(fn, j):
        ws = float(gs[fn][j]["weight"]) if gs.has_edge(fn, j) else 0.0
        return 0.5 * ws + 0.5 * sN[j]
    M.initialize(gp, gs, eta=ETA, beta=2.5); B = M.budget(gp, 2.5, signal)
    out = {"NN_nobuf": [], "SLACK_unif": [], "signal_full": []}
    for att in atk:
        M.initialize(gp, gs, eta=ETA, beta=0.0)
        out["NN_nobuf"].append(M.simulate(gp, gs, att, "NN", {"phi": 1.0})["CF"])
        M.initialize(gp, gs, eta=ETA, beta=0.0); M.apply_buffer(gp, gs, uni, B)
        out["SLACK_unif"].append(M.simulate(gp, gs, att, "SLACK", {"phi": 1.0, "alpha": 1.0})["CF"])
        M.initialize(gp, gs, eta=ETA, beta=0.0); M.apply_buffer(gp, gs, signal, B)
        out["signal_full"].append(M.simulate_kernel(
            gp, gs, att, lambda fn, j, wp, sl: wp * (sl + EPS) * ((tau(fn, j) + EPS) ** 0.25))["CF"])
    return {k: np.array(v) for k, v in out.items()}


def centrality_robustness(ds):
    gp, gs = M.load_graphs(ds)
    mux = M.compute_trust(gp, gs, 0.7)
    soc = M.compute_trust(gp, gs, 1.0); phy = M.compute_trust(gp, gs, 0.0)
    M.compute_trust(gp, gs, 0.7)
    vers = versatility(gp, gs)
    keys = sorted(mux)
    arr = lambda d: np.array([d[k] for k in keys])
    print(f"\n===== {ds.upper()} centrality robustness =====")
    print(f"  spearman(layer-mixture, versatility) = {spearmanr(arr(mux), arr(vers)).correlation:+.3f}")
    print(f"  spearman(layer-mixture, social-only) = {spearmanr(arr(mux), arr(soc)).correlation:+.3f}")
    print(f"  spearman(layer-mixture, physical-only)= {spearmanr(arr(mux), arr(phy)).correlation:+.3f}")
    print(f"  spearman(versatility, physical-only)  = {spearmanr(arr(vers), arr(phy)).correlation:+.3f}")
    random.seed(42); nodes = list(gp.nodes()); k = max(2, int(0.05 * len(nodes)))
    atk = [random.sample(nodes, k) for _ in range(NT)]
    for label, sig in [("layer-mixture", mux), ("versatility", vers)]:
        d = _decomp_with_signal(gp, gs, sig, atk)
        print(f"  [{label:13s}] CF: NN_nobuf={d['NN_nobuf'].mean():.3f}  "
              f"SLACK_unif={d['SLACK_unif'].mean():.3f}  signal_full={d['signal_full'].mean():.3f}"
              f"  (capacity dominates: {d['NN_nobuf'].mean() > d['SLACK_unif'].mean() + 0.05})")


def adaptive_degree_attack(gp, k):
    """Remove nodes one at a time, recomputing degree on the surviving graph each step."""
    h = gp.copy(); removed = []
    for _ in range(k):
        if h.number_of_nodes() == 0:
            break
        node = max(h.degree(), key=lambda x: x[1])[0]
        removed.append(node); h.remove_node(node)
    return removed


def attack_model(ds):
    gp, gs = M.load_graphs(ds); trust = M.compute_trust(gp, gs)
    nodes = list(gp.nodes()); N = len(nodes)
    static_rank = [n for n, _ in sorted(gp.degree(), key=lambda x: x[1], reverse=True)]
    par = dict(phi=1.0, theta=0.25)
    print(f"[{ds}] static vs adaptive degree attack (SA policy, eta={ETA}), CF_Size:")
    for p in (0.05, 0.10, 0.15):
        kk = max(1, int(p * N))
        M.initialize(gp, gs, eta=ETA, beta=2.5)
        cf_static = M.simulate(gp, gs, static_rank[:kk], "SA", par)["CF"]
        M.initialize(gp, gs, eta=ETA, beta=2.5)
        cf_adapt = M.simulate(gp, gs, adaptive_degree_attack(gp, kk), "SA", par)["CF"]
        print(f"    p={p:.2f} (k={kk}): static={cf_static:.3f}  adaptive={cf_adapt:.3f}  "
              f"diff={cf_adapt - cf_static:+.3f}")


if __name__ == "__main__":
    sel = sys.argv[1:] or DATASETS
    for ds in sel:
        centrality_robustness(ds)
        attack_model(ds)
