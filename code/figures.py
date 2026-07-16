"""Regenerate every figure in the paper. Run: python figures.py [dataset]."""
import os
import sys
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import model as M

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)
DATASETS = {"gowalla": 7, "brightkite": 6}
EPS = 1e-12


def ci(x):
    x = np.asarray(x, float)
    return x.mean(), (1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0)


def attacks(gp, frac, ntrial, seed=42):
    random.seed(seed)
    nodes = list(gp.nodes())
    k = max(2, int(frac * len(nodes)))
    return [random.sample(nodes, k) for _ in range(ntrial)]


def phase_transition(ds):
    gp, gs = M.load_graphs(ds); M.compute_trust(gp, gs)
    etas = np.round(np.arange(0.08, 0.20, 0.01), 2)
    atk = attacks(gp, 0.05, 50)
    curves = {"NN": [], "SLACK": [], "BETW": [], "SA": []}
    half = {"NN": [], "SLACK": [], "BETW": [], "SA": []}
    for eta in etas:
        acc = {k: [] for k in curves}
        for att in atk:
            M.initialize(gp, gs, eta=eta, beta=0.0)
            acc["NN"].append(M.simulate(gp, gs, att, "NN", {"phi": 1.0})["CF"])
            acc["SLACK"].append(M.simulate(gp, gs, att, "SLACK", {"phi": 1.0, "alpha": 1.0})["CF"])
            acc["BETW"].append(M.simulate(gp, gs, att, "BETW", {"phi": 1.0, "kappa": 1.0, "betw_floor": 0.05, "betw_cap": 20.0})["CF"])
            M.initialize(gp, gs, eta=eta, beta=2.5)
            acc["SA"].append(M.simulate(gp, gs, att, "SA", {"phi": 1.0, "theta": 0.25})["CF"])
        for k in curves:
            m, h = ci(acc[k]); curves[k].append(m); half[k].append(h)
    plt.figure(figsize=(7, 4.5))
    for k, mk in [("NN", "o"), ("SLACK", "s"), ("BETW", "^"), ("SA", "D")]:
        m = np.array(curves[k]); h = np.array(half[k])
        plt.plot(etas, m, marker=mk, lw=2, label=k)
        plt.fill_between(etas, np.clip(m - h, 0, 1), np.clip(m + h, 0, 1), alpha=.15)
    plt.xlabel(r"Capacity tolerance $\eta$"); plt.ylabel(r"Cascade size $CF\_Size$ (mean, 95% CI)")
    plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(os.path.join(OUT, f"phase_transition_{ds}.png"), dpi=200); plt.close()


def performance(ds):
    k = DATASETS[ds]
    gp, gs = M.load_graphs(ds); M.compute_trust(gp, gs)
    hubs = sorted(gp.nodes(), key=lambda n: gp.degree(n), reverse=True)[:k]
    methods = {"NN": ("NN", 0.0, {"phi": 1.0}), "SLACK": ("SLACK", 0.0, {"phi": 1.0, "alpha": 1.0}),
               "BETW": ("BETW", 0.0, {"phi": 1.0, "kappa": 1.0, "betw_floor": 0.05, "betw_cap": 20.0}),
               "SA": ("SA", 2.5, {"phi": 1.0, "theta": 0.25})}
    slr, steps = [], []
    for pol, beta, par in methods.values():
        M.initialize(gp, gs, eta=0.15, beta=beta)
        r = M.simulate(gp, gs, set(hubs), pol, par)
        slr.append(r["SLR"]); steps.append(r["steps"])
    x = np.arange(len(methods)); w = 0.34
    fig, ax1 = plt.subplots(figsize=(7, 4.2))
    ax1.bar(x - w / 2, slr, w, color="#1f77b4", label="SLR"); ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Surviving Load Ratio"); ax1.set_xticks(x); ax1.set_xticklabels(list(methods))
    ax2 = ax1.twinx(); ax2.bar(x + w / 2, steps, w, color="#ff7f0e", alpha=.75, label="Steps")
    ax2.set_ylabel("Convergence steps")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, f"performance_{ds}.png"), dpi=200); plt.close()


def vulnerability(ds):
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
    rnd, rci, dg, be, tr = [], [], [], [], []
    peff = []
    for p in ps:
        k = max(1, int(p * N)); peff.append(k / N)
        random.seed(42); tmp = []
        for _ in range(30):
            M.initialize(gp, gs, eta=0.15, beta=2.5)
            tmp.append(M.simulate(gp, gs, random.sample(nodes, k), "SA", par)["CF"])
        m, h = ci(tmp); rnd.append(m); rci.append(h)   # 95% CI (random attack, 30 trials)
        for rank, out in [(deg_rank, dg), (bet_rank, be), (tr_rank, tr)]:
            M.initialize(gp, gs, eta=0.15, beta=2.5)
            out.append(M.simulate(gp, gs, rank[:k], "SA", par)["CF"])  # deterministic (static ranking)
    peff = np.array(peff)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    rnd = np.array(rnd); rci = np.array(rci)
    ax[0].plot(peff, rnd, "o-", color="green", label="Random (95% CI)")
    ax[0].fill_between(peff, np.clip(rnd - rci, 0, 1), np.clip(rnd + rci, 0, 1), color="green", alpha=.15)
    for y, c, m, lb in [(dg, "orange", "s", "Degree"), (be, "purple", "^", "Betweenness"), (tr, "red", "D", "Trust")]:
        ax[0].plot(peff, y, marker=m, color=c, label=lb + "-targeted")
    ax[0].set_title("Total cascade"); ax[0].set_xlabel("Attack fraction $p$"); ax[0].set_ylabel(r"$CF\_Size$"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.4)
    for y, c, m, lb in [(rnd, "green", "o", "Random"), (dg, "orange", "s", "Degree"), (be, "purple", "^", "Betweenness"), (tr, "red", "D", "Trust")]:
        ax[1].plot(peff, np.clip(np.array(y) - peff, 0, 1), marker=m, color=c, label=lb)
    ax[1].set_title("Secondary cascade ($CF\\_Size-p$)"); ax[1].set_xlabel("Attack fraction $p$"); ax[1].grid(alpha=.4)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, f"vulnerability_{ds}.png"), dpi=200); plt.close()


def sensitivity(ds):
    gp, gs = M.load_graphs(ds); M.compute_trust(gp, gs)
    phis = [0.5, 1.0, 1.5, 2.0]; thetas = [0.0, 0.5, 1.0, 1.5, 2.0]
    nodes = list(gp.nodes()); k = max(2, int(0.05 * len(nodes)))
    H = np.zeros((len(phis), len(thetas)))
    for i, phi in enumerate(phis):
        for j, th in enumerate(thetas):
            random.seed(42); tmp = []
            for _ in range(30):
                M.initialize(gp, gs, eta=0.15, beta=2.5)
                pol = "SA" if th > 0 else "NN"
                tmp.append(M.simulate(gp, gs, random.sample(nodes, k), pol, {"phi": phi, "theta": th})["CF"])
            H[i, j] = np.mean(tmp)
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(H, origin="lower", cmap="YlOrRd", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(thetas))); ax.set_xticklabels(thetas); ax.set_yticks(range(len(phis))); ax.set_yticklabels(phis)
    ax.set_xlabel(r"Trust sensitivity $\theta$"); ax.set_ylabel(r"Spatial decay $\phi$")
    for i in range(len(phis)):
        for j in range(len(thetas)):
            ax.text(j, i, f"{H[i,j]*100:.0f}%", ha="center", va="center", color="black" if H[i, j] < .6 else "white", fontsize=9)
    fig.colorbar(im, label="Cascade size"); plt.tight_layout()
    plt.savefig(os.path.join(OUT, f"heatmap_{ds}.png"), dpi=200); plt.close()


def _matched(gp, gs, trust, eta=0.15, beta=2.5):
    M.initialize(gp, gs, eta=eta, beta=beta)
    return M.budget(gp, beta, trust)


def decomposition(ds):
    gp, gs = M.load_graphs(ds); trust = M.compute_trust(gp, gs)
    etas = [0.10, 0.12, 0.13, 0.14, 0.15, 0.16, 0.18]; atk = attacks(gp, 0.05, 50)
    uni = {n: 1.0 for n in gp.nodes()}
    lab = {"NN_nobuf": ("#888", "o"), "NN_unifbuf": ("#1f77b4", "s"), "SLACK_unifbuf": ("#2ca02c", "^"), "SA_full": ("#d62728", "D")}
    res = {k: ([], []) for k in lab}
    for eta in etas:
        B = _matched(gp, gs, trust, eta); acc = {k: [] for k in lab}
        for att in atk:
            M.initialize(gp, gs, eta=eta, beta=0.0)
            acc["NN_nobuf"].append(M.simulate(gp, gs, att, "NN", {"phi": 1.0})["CF"])
            M.initialize(gp, gs, eta=eta, beta=0.0); M.apply_buffer(gp, gs, uni, B)
            acc["NN_unifbuf"].append(M.simulate(gp, gs, att, "NN", {"phi": 1.0})["CF"])
            M.initialize(gp, gs, eta=eta, beta=0.0); M.apply_buffer(gp, gs, uni, B)
            acc["SLACK_unifbuf"].append(M.simulate(gp, gs, att, "SLACK", {"phi": 1.0, "alpha": 1.0})["CF"])
            M.initialize(gp, gs, eta=eta, beta=0.0); M.apply_buffer(gp, gs, trust, B)
            acc["SA_full"].append(M.simulate(gp, gs, att, "SA", {"phi": 1.0, "theta": 0.25})["CF"])
        for k in lab:
            m, h = ci(acc[k]); res[k][0].append(m); res[k][1].append(h)
    plt.figure(figsize=(6.5, 4.3))
    names = {"NN_nobuf": "NN, no buffer", "NN_unifbuf": "NN + uniform buffer", "SLACK_unifbuf": "Slack + uniform buffer", "SA_full": "Social-Aware"}
    for k, (c, mk) in lab.items():
        m = np.array(res[k][0]); h = np.array(res[k][1])
        plt.plot(etas, m, marker=mk, color=c, lw=2, label=names[k]); plt.fill_between(etas, m - h, m + h, color=c, alpha=.12)
    plt.xlabel(r"Capacity tolerance $\eta$"); plt.ylabel(r"$CF\_Size$ (mean, 95% CI)")
    plt.legend(fontsize=8); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(os.path.join(OUT, f"decomposition_{ds}.png"), dpi=200); plt.close()


def _scores(gp, gs, trust):
    deg = {n: float(gp.degree(n)) for n in gp.nodes()}; pr = M.physical_pagerank(gp)
    def nrm(d):
        v = np.array(list(d.values()), float); lo, hi = v.min(), v.max()
        return {k: (x - lo) / (hi - lo + EPS) for k, x in d.items()}
    return deg, pr, nrm(deg), nrm(pr)


def alignment(ds):
    gp, gs = M.load_graphs(ds); trust = M.compute_trust(gp, gs)
    etas = [0.10, 0.12, 0.13, 0.14, 0.15, 0.16, 0.18]; atk = attacks(gp, 0.05, 50)
    deg, pr, degN, prN = _scores(gp, gs, trust)
    uni = {n: 1.0 for n in gp.nodes()}
    def tau(fn, j):
        ws = float(gs[fn][j]["weight"]) if gs.has_edge(fn, j) else 0.0
        return 0.5 * ws + 0.5 * float(gs.nodes[j].get("T_i", 0.0))
    K = {"SLACK_unif": (uni, lambda fn, j, wp, sl: (wp) * (sl + EPS)),
         "deg_align": (deg, lambda fn, j, wp, sl: (wp) * (sl + EPS) * ((degN[j] + EPS) ** 0.25)),
         "pr_align": (pr, lambda fn, j, wp, sl: (wp) * (sl + EPS) * ((prN[j] + EPS) ** 0.25)),
         "trust_align": (dict(trust), lambda fn, j, wp, sl: (wp) * (sl + EPS) * ((tau(fn, j) + EPS) ** 0.25))}
    sty = {"SLACK_unif": ("#1f77b4", "o", "Slack + uniform"), "deg_align": ("#2ca02c", "s", "Degree-concentrated + aligned"),
           "pr_align": ("#9467bd", "^", "PageRank-concentrated + aligned"), "trust_align": ("#d62728", "D", "Trust-concentrated + aligned")}
    res = {k: ([], []) for k in K}
    for eta in etas:
        B = _matched(gp, gs, trust, eta); acc = {k: [] for k in K}
        for att in atk:
            for k, (sc, ker) in K.items():
                M.initialize(gp, gs, eta=eta, beta=0.0); M.apply_buffer(gp, gs, sc, B)
                acc[k].append(M.simulate_kernel(gp, gs, att, ker)["CF"])
        for k in K:
            m, h = ci(acc[k]); res[k][0].append(m); res[k][1].append(h)
    plt.figure(figsize=(6.5, 4.3))
    for k, (c, mk, lb) in sty.items():
        m = np.array(res[k][0]); h = np.array(res[k][1])
        plt.plot(etas, m, marker=mk, color=c, lw=2, label=lb); plt.fill_between(etas, m - h, m + h, color=c, alpha=.12)
    plt.xlabel(r"Capacity tolerance $\eta$"); plt.ylabel(r"$CF\_Size$ (mean, 95% CI)")
    plt.legend(fontsize=8); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(os.path.join(OUT, f"alignment_{ds}.png"), dpi=200); plt.close()


def conditional(ds, rmin=0.7):
    gp, gs = M.load_graphs(ds); trust = M.compute_trust(gp, gs)
    etas = [0.10, 0.12, 0.13, 0.14, 0.15, 0.16, 0.18]; atk = attacks(gp, 0.05, 50)
    deg, pr, degN, prN = _scores(gp, gs, trust)
    uni = {n: 1.0 for n in gp.nodes()}
    def tau(fn, j):
        ws = float(gs[fn][j]["weight"]) if gs.has_edge(fn, j) else 0.0
        return 0.5 * ws + 0.5 * float(gs.nodes[j].get("T_i", 0.0))
    K = {"SLACK_unif": (uni, lambda fn, j, wp, sl: (wp) * (sl + EPS)),
         "deg_align": (deg, lambda fn, j, wp, sl: (wp) * (sl + EPS) * ((degN[j] + EPS) ** 0.25)),
         "trust_align": (dict(trust), lambda fn, j, wp, sl: (wp) * (sl + EPS) * ((tau(fn, j) + EPS) ** 0.25))}
    sty = {"SLACK_unif": ("#1f77b4", "o", "Slack + uniform (non-trust)"), "deg_align": ("#2ca02c", "s", "Degree-concentrated + aligned"),
           "trust_align": ("#d62728", "D", "Trust-aware (trust=reliability)")}
    res = {k: ([], []) for k in K}
    for eta in etas:
        B = _matched(gp, gs, trust, eta); acc = {k: [] for k in K}
        for att in atk:
            for k, (sc, ker) in K.items():
                M.initialize(gp, gs, eta=eta, beta=0.0); M.apply_buffer(gp, gs, sc, B)
                acc[k].append(M.simulate_kernel(gp, gs, att, ker, rmin=rmin)["SLR"])
        for k in K:
            m, h = ci(acc[k]); res[k][0].append(m); res[k][1].append(h)
    plt.figure(figsize=(6.5, 4.3))
    for k, (c, mk, lb) in sty.items():
        m = np.array(res[k][0]); h = np.array(res[k][1])
        plt.plot(etas, m, marker=mk, color=c, lw=2, label=lb); plt.fill_between(etas, m - h, m + h, color=c, alpha=.12)
    plt.xlabel(r"Capacity tolerance $\eta$"); plt.ylabel("Surviving Load Ratio (mean, 95% CI)")
    plt.legend(fontsize=8); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(os.path.join(OUT, f"conditional_{ds}.png"), dpi=200); plt.close()


# `alignment` and `conditional` are superseded by the R2 factorial (factorial.py) and the
# independent-reliability redesign (reliability_indep.py); they are kept as functions for
# reference but excluded from the default regeneration set.
ALL = [phase_transition, performance, vulnerability, sensitivity, decomposition]

if __name__ == "__main__":
    sel = sys.argv[1:] or list(DATASETS)
    for ds in sel:
        for fn in ALL:
            fn(ds)
            print(f"{ds}: {fn.__name__} done")
