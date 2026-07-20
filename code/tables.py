"""Reproduce the paper's numeric tables. Run: python tables.py [dataset]."""
import sys
import random
import numpy as np
import networkx as nx
import model as M
import stats_paired as SP

DATASETS = {"gowalla": 7, "brightkite": 6}
EPS = 1e-12


def ci(x):
    x = np.asarray(x, float)
    return x.mean(), (1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0)


def context(ds):
    k = DATASETS[ds]
    gp, gs = M.load_graphs(ds); M.compute_trust(gp, gs)
    M.initialize(gp, gs, eta=0.15, beta=2.5)
    cstar = [gp.nodes[n]["C_i_star"] for n in gp.nodes()]
    deg = [d for _, d in gp.degree()]
    print(f"[{ds}] context: |N|={gp.number_of_nodes()} |E^P|={gp.number_of_edges()} "
          f"|E^S|={gs.number_of_edges()} kbar={np.mean(deg):.1f} "
          f"attacked={k} frac={k/gp.number_of_nodes():.3f} "
          f"C_med=115 Cstar_med={np.median(cstar):.3f} IQR={np.percentile(cstar,75)-np.percentile(cstar,25):.3f}")


def ablation(ds):
    gp, gs = M.load_graphs(ds); M.compute_trust(gp, gs)
    nodes = list(gp.nodes()); random.seed(42)
    atk = [random.sample(nodes, max(2, int(0.05 * len(nodes)))) for _ in range(20)]
    mech = {"no_trust": ("NN", 0.0, {"phi": 1.0}), "cap_only": ("NN", 2.5, {"phi": 1.0}),
            "redist_only": ("SA", 0.0, {"phi": 1.0, "theta": 0.25}), "full": ("SA", 2.5, {"phi": 1.0, "theta": 0.25})}
    print(f"[{ds}] ablation (n=20, eta=0.14): mechanism  CF  SLR  NE  steps (mean +/- 95% CI)")
    for load in ("uniform", "degree"):
        print(f"  load={load}")
        for name, (pol, beta, par) in mech.items():
            cf, slr, ne, st = [], [], [], []
            for att in atk:
                M.initialize(gp, gs, eta=0.14, beta=beta, load_mode=load)
                r = M.simulate(gp, gs, att, pol, par, ne=True)
                cf.append(r["CF"]); slr.append(r["SLR"]); ne.append(r["NE"]); st.append(r["steps"])
            print(f"    {name:12s} {ci(cf)[0]:.2f}+/-{ci(cf)[1]:.2f}  {ci(slr)[0]:.2f}+/-{ci(slr)[1]:.2f}  "
                  f"{ci(ne)[0]:.3f}+/-{ci(ne)[1]:.3f}  {ci(st)[0]:.1f}+/-{ci(st)[1]:.1f}")


def spearman(ds):
    from scipy.stats import spearmanr
    gp, gs = M.load_graphs(ds)
    mux = M.compute_trust(gp, gs, 0.7); soc = M.compute_trust(gp, gs, 1.0); phy = M.compute_trust(gp, gs, 0.0)
    keys = sorted(mux)
    a = lambda d: np.array([d[k] for k in keys])
    print(f"[{ds}] spearman(mux,social)={spearmanr(a(mux),a(soc)).correlation:.3f} "
          f"spearman(mux,physical)={spearmanr(a(mux),a(phy)).correlation:.3f}")


def matched_buffers(ds):
    gp, gs = M.load_graphs(ds); trust = M.compute_trust(gp, gs)
    nodes = list(gp.nodes()); random.seed(42)
    atk = [random.sample(nodes, max(2, int(0.05 * len(nodes)))) for _ in range(50)]
    deg = {n: float(gp.degree(n)) for n in nodes}; pr = M.physical_pagerank(gp)
    soc = M.compute_trust(gp, gs, 1.0); M.compute_trust(gp, gs, 0.7)
    M.initialize(gp, gs, eta=0.15, beta=2.5); B = M.budget(gp, 2.5, trust)
    bufs = {"uniform": {n: 1.0 for n in nodes}, "degree": deg,
            "phys_PR": pr, "social_PR": dict(soc), "trust": dict(trust)}
    print(f"[{ds}] matched-capacity buffers (eta=0.15, 5% attack, 50 trials) CF mean+/-CI:")
    # Deterministic-placement buffers: one placement, 50 attack realizations.
    for name, sc in bufs.items():
        cf = []
        for att in atk:
            M.initialize(gp, gs, eta=0.15, beta=0.0); M.apply_buffer(gp, gs, sc, B)
            cf.append(M.simulate(gp, gs, att, "NN", {"phi": 1.0})["CF"])
        m, h = ci(cf); print(f"    NN+{name:10s} {m:.3f}+/-{h:.3f}")
    # Random buffer: average over 20 INDEPENDENT allocations x 50 attacks (RC2.3).
    rcf = []
    for a in range(20):
        rng = random.Random(1000 + a); rnd = {n: rng.random() for n in nodes}
        for att in atk:
            M.initialize(gp, gs, eta=0.15, beta=0.0); M.apply_buffer(gp, gs, rnd, B)
            rcf.append(M.simulate(gp, gs, att, "NN", {"phi": 1.0})["CF"])
    m, h = ci(rcf); print(f"    NN+{'random':10s} {m:.3f}+/-{h:.3f}  (20 allocations x 50 attacks)")
    for name, pol, par in [("SLACK+uniform", "SLACK", {"phi": 1.0, "alpha": 1.0}), ("SA", "SA", {"phi": 1.0, "theta": 0.25})]:
        cf = []
        sc = bufs["uniform"] if "SLACK" in name else bufs["trust"]
        for att in atk:
            M.initialize(gp, gs, eta=0.15, beta=0.0); M.apply_buffer(gp, gs, sc, B)
            cf.append(M.simulate(gp, gs, att, pol, par)["CF"])
        m, h = ci(cf); print(f"    {name:13s} {m:.3f}+/-{h:.3f}")


def robustness(ds):
    gp, gs = M.load_graphs(ds); nodes = list(gp.nodes()); random.seed(42)
    atk = [random.sample(nodes, max(2, int(0.05 * len(nodes)))) for _ in range(30)]
    uni = {n: 1.0 for n in nodes}
    def pair(beta, theta, lam, gamma=0.5):
        trust = M.compute_trust(gp, gs, lam)
        M.initialize(gp, gs, eta=0.15, beta=beta); B = M.budget(gp, beta, trust)
        sa, sl = [], []
        for att in atk:
            M.initialize(gp, gs, eta=0.15, beta=0.0); M.apply_buffer(gp, gs, trust, B)
            sa.append(M.simulate(gp, gs, att, "SA", {"phi": 1.0, "theta": theta}, gamma=gamma)["CF"])
            M.initialize(gp, gs, eta=0.15, beta=0.0); M.apply_buffer(gp, gs, uni, B)
            sl.append(M.simulate(gp, gs, att, "SLACK", {"phi": 1.0, "alpha": 1.0})["CF"])
        return np.array(sa), np.array(sl)
    def row(label, sa, sl):
        d, bci = SP.paired_bootstrap_ci(sa, sl)
        sig = "SIG" if (bci[0] > 0 or bci[1] < 0) else "ns"
        print(f"    {label}: SA={sa.mean():.2f} SLACK={sl.mean():.2f} "
              f"diff={d:+.3f} CI[{bci[0]:+.3f},{bci[1]:+.3f}] {sig}")
        return sa
    print(f"[{ds}] robustness (SA vs SLACK+uniform at matched capacity), "
          f"per-cell paired diff (SA-SLACK) with percentile-bootstrap 95% CI over 30 shared attacks:")
    for lam in (0.3, 0.5, 0.7, 0.9):
        row(f"lambda={lam}", *pair(2.5, 0.25, lam))
    for beta in (1.0, 1.5, 2.0, 2.5):
        row(f"beta={beta}", *pair(beta, 0.25, 0.7))
    print("  gamma sweep at (lambda=0.7, beta=2.5), backing 'gamma yields identical results (omitted)':")
    ref = None
    for g in (0.3, 0.5, 0.7):
        sa = row(f"gamma={g}", *pair(2.5, 0.25, 0.7, gamma=g))
        if ref is None:
            ref = sa
        print(f"      max per-trial |CF(gamma={g}) - CF(gamma=0.3)| = {np.max(np.abs(sa - ref)):.4f}")


ALL = [context, ablation, spearman, matched_buffers, robustness]

if __name__ == "__main__":
    sel = sys.argv[1:] or list(DATASETS)
    for ds in sel:
        for fn in ALL:
            fn(ds)
