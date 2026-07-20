"""Positional residual probe (RC2.2 follow-up): exploratory, purely DESCRIPTIVE
characterization of how the matched-concentration relational placement differs
POSITIONALLY from the degree / physical-PageRank placements.

At matched (rank) concentration the placements carry (near-)identical buffer-value
multisets, so the Gowalla aligned-cell residual can only come from WHICH zones hold
the values; this probe documents where the assignments differ and how the paired
per-attack outcomes distribute. Brightkite serves as the ns control. No new causal
claims are made, and the factorial is NOT re-run (only the three aligned matched
cells are re-simulated with the same seeds, as a reproduction gate).

Run: python residual_probe.py [dataset ...] > ../paper/R2/experiments/residual_probe.txt
"""
import sys
import math
import random
import numpy as np
import networkx as nx
from scipy.stats import spearmanr
import model as M
import stats_paired as SP
import factorial as F

DATASETS = ["gowalla", "brightkite"]
DECILE = 0.10
ALIGNED_CELLS = [("degree", "degree"), ("phys_PR", "PageRank"), ("relational", "relational")]


def _top(scores, frac=DECILE):
    """Top-decile node set, deterministic tie-break by node id (degree scores have ties)."""
    k = max(1, int(round(frac * len(scores))))
    return set(sorted(scores, key=lambda n: (-scores[n], n))[:k]), k


def _buffer(scores, B):
    """Per-node added capacity under model.apply_buffer's proportional rule."""
    s = {n: max(float(scores.get(n, 0.0)), 0.0) for n in scores}
    z = sum(s.values()) or float(len(s))
    return {n: B * s[n] / z for n in s}


def _haversine_km(a, b):
    lat1, lon1, lat2, lon2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def structure(ds, gp, gs, trust, place, B):
    nodes = list(gp.nodes())
    deg = {n: float(gp.degree(n)) for n in nodes}
    pr = M.physical_pagerank(gp)
    rel = dict(trust)
    # graphs store pos=(lon, lat): lat is pos[1] (cf. model.load_graphs)
    cent_lat = np.mean([gp.nodes[n]["pos"][1] for n in nodes])
    cent_lon = np.mean([gp.nodes[n]["pos"][0] for n in nodes])
    dist = {n: _haversine_km((gp.nodes[n]["pos"][1], gp.nodes[n]["pos"][0]), (cent_lat, cent_lon)) for n in nodes}
    soc = {n: 1.0 if gs.degree(n) > 0 else 0.0 for n in nodes}
    betw = M._betweenness(gp, nodes)

    sp_deg = spearmanr([rel[n] for n in nodes], [deg[n] for n in nodes])[0]
    sp_pr = spearmanr([rel[n] for n in nodes], [pr[n] for n in nodes])[0]

    top_rel, k = _top(rel)
    top_deg, _ = _top(deg)
    top_pr, _ = _top(pr)
    jac_deg = len(top_rel & top_deg) / len(top_rel | top_deg)
    jac_pr = len(top_rel & top_pr) / len(top_rel | top_pr)

    def prof(sel):
        sel = list(sel)
        return (np.mean([deg[n] for n in sel]), np.mean([soc[n] for n in sel]),
                np.mean([dist[n] for n in sel]), 1000 * np.mean([betw[n] for n in sel]))

    print(f"[assignment geometry] (top decile k={k}, ties broken by node id)")
    print(f"  spearman(relational,degree)={sp_deg:+.3f}  spearman(relational,phys_PR)={sp_pr:+.3f}")
    print(f"  top-decile Jaccard: vs degree={jac_deg:.3f}  vs phys_PR={jac_pr:.3f}")
    for lab, sel in [("rel", top_rel), ("degree", top_deg), ("phys_PR", top_pr), ("graph", nodes)]:
        d_, s_, c_, b_ = prof(sel)
        print(f"  top-decile profile [{lab}]: mean phys degree={d_:.1f}  socially-connected share={s_:.2f}  "
              f"dist-to-centroid km={c_:.2f}  betweenness x1000={b_:.1f}")
    arts = list(nx.articulation_points(nx.Graph(gp)))
    b_rel = _buffer(place["relational"], B)
    art_mass = sum(b_rel[n] for n in arts) / B if arts else 0.0
    print(f"  articulation points in G^P: {len(arts)} (relational buffer mass on them: {art_mass:.3f})"
          f"{' -- degenerate, omitted from table' if len(arts) < 2 else ''}")
    for lab, other in [("degree", "degree"), ("phys_PR", "phys_PR")]:
        a = np.sort(np.array(list(_buffer(place["relational"], B).values())))
        b = np.sort(np.array(list(_buffer(place[other], B).values())))
        print(f"  matched buffer-value multiset max gap: rel-vs-{lab}={np.max(np.abs(a - b)) / B:.4f}")


def outcome(ds, gp, gs, trust, place, route, atk):
    M.initialize(gp, gs, eta=F.ETA, beta=2.5)
    B = M.budget(gp, 2.5, trust)
    cf = {}
    destroyed = {}
    for pi, ri in ALIGNED_CELLS:
        buf = _buffer(place[pi], B)
        ker = F._kernel(ri, route)
        runs, dest = [], []
        for att in atk:
            M.initialize(gp, gs, eta=F.ETA, beta=0.0)
            M.apply_buffer(gp, gs, place[pi], B)
            runs.append(M.simulate_kernel(gp, gs, att, ker)["CF"])
            dest.append(sum(buf[n] for n in att) / B)
        cf[pi] = np.array(runs)
        destroyed[pi] = np.array(dest)
    print(f"[outcome side] aligned matched cells, shared {len(atk)} attacks (reproduces factorial.txt)")
    print(f"  cell means: relational={cf['relational'].mean():.3f}  degree={cf['degree'].mean():.3f}  "
          f"phys_PR={cf['phys_PR'].mean():.3f}")
    for other in ("degree", "phys_PR"):
        r = SP.compare(cf["relational"], cf[other])
        d = cf["relational"] - cf[other]
        win = int(np.sum(d < -1e-12)); loss = int(np.sum(d > 1e-12)); tie = len(d) - win - loss
        nz = np.abs(d[np.abs(d) > 1e-12])
        mean_nz = float(np.mean(nz)) if len(nz) else 0.0
        print(f"  paired rel-vs-{other}: diff={r['diff']:+.3f} CI[{r['diff_ci'][0]:+.3f},{r['diff_ci'][1]:+.3f}] "
              f"{'SIG' if r['significant'] else 'ns'}  win/tie/loss={win}/{tie}/{loss}  "
              f"mean|diff| non-ties={mean_nz:.2f}")
    for pi in ("relational", "degree", "phys_PR"):
        rho = spearmanr(cf[pi], destroyed[pi])[0]
        print(f"  spearman(CF, destroyed-buffer share) [{pi}]: {rho:+.3f}")


def run(ds):
    gp, gs = M.load_graphs(ds)
    trust = M.compute_trust(gp, gs)
    random.seed(42)
    nodes = list(gp.nodes())
    k = max(2, int(0.05 * len(nodes)))
    atk = [random.sample(nodes, k) for _ in range(F.NT)]
    place, route = F._signals(gp, gs, trust, matched=True)
    M.initialize(gp, gs, eta=F.ETA, beta=2.5)
    B = M.budget(gp, 2.5, trust)
    print(f"===== {ds.upper()} positional residual probe "
          f"(matched concentration, eta={F.ETA}, {F.NT} paired trials, theta={F.THETA}) =====")
    structure(ds, gp, gs, trust, place, B)
    outcome(ds, gp, gs, trust, place, route, atk)
    print()


if __name__ == "__main__":
    for ds in (sys.argv[1:] or DATASETS):
        run(ds)
