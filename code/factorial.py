"""Full capacity-placement x routing factorial (RC2.2 / RC2.8).

Crosses 5 capacity-placement policies (uniform, degree, physical-PageRank, social-PageRank,
relational/multiplex-trust) INDEPENDENTLY against 5 routing policies (distance-only,
slack-aware, degree-guided, PageRank-guided, relationally-guided) at a matched total capacity
budget B. Because equal total capacity does not control capacity *concentration*, we run the
factorial twice: once with the raw scores and once with rank-normalized scores that force a
MATCHED concentration (identical Gini/entropy across placements). We report the 5x5 CF_Size
heatmaps, the per-placement Gini/entropy, and the paired aligned-vs-misaligned interaction
effect. A separate pass tests whether targeted-attack vulnerability is merely inherited by every
concentrated placement or is created by the trust-aligned policy.

Run: python factorial.py [dataset ...]
"""
import os
import sys
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
from scipy.stats import rankdata
import model as M
import stats_paired as SP

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)
DATASETS = ["gowalla", "brightkite"]
EPS = 1e-12
ETA = 0.15
NT = 50
THETA = 0.25

PLACE = ["uniform", "degree", "phys_PR", "social_PR", "relational"]
ROUTE = ["distance", "slack", "degree", "PageRank", "relational"]
# aligned (placement, routing) cells: concentration signal matched to routing signal
ALIGNED = {("degree", "degree"), ("phys_PR", "PageRank"), ("social_PR", "relational"),
           ("relational", "relational"), ("uniform", "slack")}


def _mm(d):
    v = np.array(list(d.values()), float); lo, hi = v.min(), v.max()
    return {k: (x - lo) / (hi - lo + EPS) for k, x in d.items()}


def _rank(d):
    keys = list(d); v = np.array([d[k] for k in keys], float)
    r = (rankdata(v) - 1) / (len(v) - 1) if len(v) > 1 else np.ones(len(v))
    return dict(zip(keys, r))


def _signals(gp, gs, trust, matched):
    """Placement score dicts and routing node-score dicts, either raw (min-max) or
    rank-normalized (matched concentration)."""
    deg = {n: float(gp.degree(n)) for n in gp.nodes()}
    pr = M.physical_pagerank(gp)
    soc = M.compute_trust(gp, gs, 1.0)          # social-only PageRank (lam=1)
    M.compute_trust(gp, gs, 0.7)                # restore multiplex trust on node attrs
    uni = {n: 1.0 for n in gp.nodes()}
    tf = _rank if matched else _mm
    place = {"uniform": uni, "degree": tf(deg), "phys_PR": tf(pr),
             "social_PR": tf(dict(soc)), "relational": tf(dict(trust))}
    route = {"degree": tf(deg), "PageRank": tf(pr), "relational": tf(dict(trust))}
    return place, route


def _kernel(name, route):
    if name == "distance":
        return lambda fn, j, wp, sl: wp
    if name == "slack":
        return lambda fn, j, wp, sl: wp * (sl + EPS)
    sc = route[name]
    return lambda fn, j, wp, sl: wp * ((sc[j] + EPS) ** THETA)


def factorial_matrix(gp, gs, trust, atk, matched):
    place, route = _signals(gp, gs, trust, matched)
    M.initialize(gp, gs, eta=ETA, beta=2.5); B = M.budget(gp, 2.5, trust)
    cells = {}   # (p,r) -> per-trial CF array
    ginis = {}
    for pi in PLACE:
        for att_i, att in enumerate(atk):
            # simulate_kernel is non-mutating (reads node attrs into local dicts), so one
            # buffer application per trial serves all five routings.
            M.initialize(gp, gs, eta=ETA, beta=0.0)
            M.apply_buffer(gp, gs, place[pi], B)
            if att_i == 0:
                added = np.array([gp.nodes[n]["C_i_star"] - gp.nodes[n]["C_i"] for n in gp.nodes()])
                ginis[pi] = (SP.gini(added), SP.entropy(added))
            for ri in ROUTE:
                ker = _kernel(ri, route)
                cells.setdefault((pi, ri), []).append(M.simulate_kernel(gp, gs, att, ker)["CF"])
    H = np.array([[np.mean(cells[(pi, ri)]) for ri in ROUTE] for pi in PLACE])
    return H, cells, ginis


def _heat(ax, H, title):
    im = ax.imshow(H, origin="upper", cmap="YlOrRd", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(ROUTE))); ax.set_xticklabels(ROUTE, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(PLACE))); ax.set_yticklabels(PLACE, fontsize=8)
    ax.set_xlabel("routing"); ax.set_ylabel("capacity placement")
    for i in range(len(PLACE)):
        for j in range(len(ROUTE)):
            ax.text(j, i, f"{H[i,j]*100:.0f}", ha="center", va="center",
                    color="black" if H[i, j] < .6 else "white", fontsize=8)
    ax.set_title(title, fontsize=9)
    return im


def run(ds):
    gp, gs = M.load_graphs(ds); trust = M.compute_trust(gp, gs)
    random.seed(42); nodes = list(gp.nodes()); k = max(2, int(0.05 * len(nodes)))
    atk = [random.sample(nodes, k) for _ in range(NT)]
    Hr, cr, gr = factorial_matrix(gp, gs, trust, atk, matched=False)
    Hm, cm, gm = factorial_matrix(gp, gs, trust, atk, matched=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    im = _heat(ax[0], Hr, f"{ds}: raw scores (CF_Size %)")
    _heat(ax[1], Hm, f"{ds}: matched concentration (rank)")
    fig.colorbar(im, ax=ax, shrink=.8, label="CF_Size")
    plt.savefig(os.path.join(OUT, f"factorial_{ds}.png"), dpi=200, bbox_inches="tight"); plt.close()

    print(f"\n===== {ds.upper()} factorial (eta={ETA}, {NT} paired trials, theta={THETA}) =====")
    print("rows=placement, cols=routing. RAW score CF_Size:")
    print("             " + " ".join(f"{r:>10}" for r in ROUTE))
    for i, pi in enumerate(PLACE):
        print(f"  {pi:11s} " + " ".join(f"{Hr[i,j]:10.3f}" for j in range(len(ROUTE))))
    print("MATCHED-concentration (rank) CF_Size:")
    print("             " + " ".join(f"{r:>10}" for r in ROUTE))
    for i, pi in enumerate(PLACE):
        print(f"  {pi:11s} " + " ".join(f"{Hm[i,j]:10.3f}" for j in range(len(ROUTE))))
    print("per-placement buffer concentration (Gini / entropy): raw vs matched")
    for pi in PLACE:
        print(f"  {pi:11s} raw Gini={gr[pi][0]:.3f} ent={gr[pi][1]:.3f} | "
              f"matched Gini={gm[pi][0]:.3f} ent={gm[pi][1]:.3f}")

    # paired aligned-vs-misaligned interaction for each concentrated placement
    print("interaction (aligned vs mean-misaligned routing, paired diff & 95% CI), matched concentration:")
    for pi in ["degree", "phys_PR", "relational"]:
        aligned_r = {"degree": "degree", "phys_PR": "PageRank", "relational": "relational"}[pi]
        a = np.array(cm[(pi, aligned_r)])
        mis = [np.array(cm[(pi, ri)]) for ri in ROUTE if ri not in ("distance", aligned_r)]
        mis_mean = np.mean(mis, axis=0)
        diff, ciq = SP.paired_bootstrap_ci(a, mis_mean)
        print(f"    {pi:11s} aligned={a.mean():.3f} misaligned={mis_mean.mean():.3f} "
              f"diff={diff:+.3f} CI[{ciq[0]:+.3f},{ciq[1]:+.3f}]")

    # is the relational (trust) placement uniquely good once concentration is matched?
    print("trust-vs-nonsocial at MATCHED concentration (aligned routings, paired):")
    tr = np.array(cm[("relational", "relational")])
    for pi, ri in [("degree", "degree"), ("phys_PR", "PageRank")]:
        comp = SP.compare(tr, np.array(cm[(pi, ri)]))
        print(f"    relational-aligned vs {pi}-aligned: diff={comp['diff']:+.3f} "
              f"CI[{comp['diff_ci'][0]:+.3f},{comp['diff_ci'][1]:+.3f}] "
              f"{'SIG' if comp['significant'] else 'ns'}")
    return Hr, Hm


def vulnerability_matched(ds):
    """Targeted attacks under matched non-social AND relational placements (aligned routing):
    test whether central-node fragility is merely inherited by every concentrated policy or is
    created by the trust-aligned policy."""
    gp, gs = M.load_graphs(ds); trust = M.compute_trust(gp, gs)
    nodes = list(gp.nodes()); N = len(nodes)
    deg = {n: float(gp.degree(n)) for n in nodes}; pr = M.physical_pagerank(gp)
    degN, prN, trN = _mm(deg), _mm(pr), _mm(dict(trust))
    deg_rank = [n for n, _ in sorted(gp.degree(), key=lambda x: x[1], reverse=True)]
    tr_rank = [n for n, _ in sorted(trust.items(), key=lambda x: x[1], reverse=True)]
    M.initialize(gp, gs, eta=ETA, beta=2.5); B = M.budget(gp, 2.5, trust)
    policies = {
        "uniform+slack": ({n: 1.0 for n in nodes}, lambda fn, j, wp, sl: wp * (sl + EPS)),
        "degree-aligned": (deg, lambda fn, j, wp, sl: wp * (sl + EPS) * ((degN[j] + EPS) ** THETA)),
        "PR-aligned": (pr, lambda fn, j, wp, sl: wp * (sl + EPS) * ((prN[j] + EPS) ** THETA)),
        "trust-aligned": (dict(trust), lambda fn, j, wp, sl: wp * (sl + EPS) * ((trN[j] + EPS) ** THETA)),
    }
    print(f"[{ds}] matched-policy vulnerability: targeted CF_Size at p (deterministic static rankings)")
    for atkname, rank in [("degree-targeted", deg_rank), ("trust-targeted", tr_rank)]:
        print(f"  {atkname}:")
        for p in (0.05, 0.10):
            kk = max(1, int(p * N))
            row = []
            for pname, (sc, ker) in policies.items():
                M.initialize(gp, gs, eta=ETA, beta=0.0); M.apply_buffer(gp, gs, sc, B)
                cf = M.simulate_kernel(gp, gs, rank[:kk], ker)["CF"]
                row.append(f"{pname}={cf:.3f}")
            print(f"    p={p:.2f}: " + "  ".join(row))


if __name__ == "__main__":
    sel = sys.argv[1:] or DATASETS
    for ds in sel:
        run(ds)
        vulnerability_matched(ds)
