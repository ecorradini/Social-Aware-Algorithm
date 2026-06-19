"""Multiplex socio-technical cascade model: graph loading, multiplex-PageRank
relational signal, overload-cascade simulator, and capacity-budget tools."""
import os
import pickle
import numpy as np
import networkx as nx
from sklearn.metrics.pairwise import haversine_distances

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
EARTH_RADIUS_KM = 6371.0
MAX_RADIUS_KM = 5.0
DAMPING = 0.85
LAMBDA = 0.7
GAMMA = 0.5


def load_graphs(dataset, radius_km=MAX_RADIUS_KM):
    with open(os.path.join(DATA_DIR, f"{dataset}_G_physical.pkl"), "rb") as f:
        gp = nx.Graph(pickle.load(f))
    with open(os.path.join(DATA_DIR, f"{dataset}_G_social.pkl"), "rb") as f:
        gs = nx.DiGraph(pickle.load(f))
    gp.remove_edges_from(list(gp.edges()))
    nodes = list(gp.nodes())
    coords = [[np.radians(gp.nodes[n]["pos"][1]), np.radians(gp.nodes[n]["pos"][0])] for n in nodes]
    dist = haversine_distances(coords, coords) * EARTH_RADIUS_KM
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            if dist[i, j] <= radius_km:
                gp.add_edge(nodes[i], nodes[j], weight=1.0 / (dist[i, j] + 0.1))
    mx = max((d["weight"] for _, _, d in gp.edges(data=True)), default=1.0)
    for u, v, d in gp.edges(data=True):
        d["weight"] /= mx
    return gp, gs


def _rescale(d, eps=1e-12):
    v = np.array(list(d.values()), dtype=float)
    lo, hi = v.min(), v.max()
    return {k: float((x - lo) / (hi - lo + eps)) for k, x in d.items()}


def multiplex_pagerank(gp, gs, alpha=DAMPING, lam=LAMBDA, max_iter=1000, tol=1e-8):
    nodes = list(gp.nodes())
    n = len(nodes)
    if n == 0:
        return {}
    ap = nx.to_numpy_array(gp, nodelist=nodes, weight="weight", dtype=float)
    asoc = nx.to_numpy_array(gs, nodelist=nodes, weight="weight", dtype=float)
    dp = ap.sum(axis=1); dp[dp == 0] = 1.0
    pp = ap / dp[:, None]; pp[ap.sum(axis=1) == 0] = 1.0 / n
    ds = asoc.sum(axis=1); ds[ds == 0] = 1.0
    ps = asoc / ds[:, None]; ps[asoc.sum(axis=1) == 0] = 1.0 / n
    pmux = lam * ps + (1.0 - lam) * pp
    t = np.ones(n) / n
    tele = np.ones(n) / n
    for _ in range(max_iter):
        tn = alpha * pmux.T.dot(t) + (1.0 - alpha) * tele
        if np.abs(tn - t).sum() < tol:
            return {nodes[i]: float(tn[i]) for i in range(n)}
        t = tn
    return {nodes[i]: float(t[i]) for i in range(n)}


def compute_trust(gp, gs, lam=LAMBDA):
    scores = _rescale(multiplex_pagerank(gp, gs, lam=lam))
    nx.set_node_attributes(gp, scores, "T_i")
    nx.set_node_attributes(gs, scores, "T_i")
    return scores


def initialize(gp, gs, base_load=100.0, eta=0.15, beta=0.0, load_mode="uniform"):
    nodes = list(gp.nodes())
    deg = dict(gp.degree())
    trust = {n: float(gp.nodes[n].get("T_i", gs.nodes[n].get("T_i", 0.0))) for n in nodes}
    if load_mode == "uniform":
        raw = {n: 1.0 for n in nodes}
    elif load_mode == "degree":
        raw = {n: float(max(deg.get(n, 0), 0.0)) for n in nodes}
    elif load_mode == "trust":
        raw = {n: float(max(trust.get(n, 0.0), 0.0)) for n in nodes}
    else:
        raise ValueError(load_mode)
    z = sum(raw.values()) or float(len(nodes))
    total = base_load * len(nodes)
    l0 = {n: total * raw[n] / z for n in nodes}
    for n in nodes:
        c = l0[n] * (1.0 + eta)
        cs = c * (1.0 + beta * trust[n])
        gp.nodes[n].update(T_i=trust[n], L_0=l0[n], L_t=l0[n], C_i=c, C_i_star=cs)
        gs.nodes[n].update(T_i=trust[n], L_t=l0[n], C_i_star=cs)


def network_efficiency(gp, active, eps=1e-12):
    nodes = list(active)
    if len(nodes) < 2:
        return 0.0
    h = gp.subgraph(nodes).copy()
    if h.number_of_edges() == 0:
        return 0.0
    for u, v, d in h.edges(data=True):
        d["_c"] = 1.0 / max(float(d.get("weight", 0.0)), eps)
    tot = 0.0
    lengths = dict(nx.all_pairs_dijkstra_path_length(h, weight="_c"))
    for i in nodes:
        di = lengths.get(i, {})
        for j in nodes:
            if j != i and di.get(j, 0) and di[j] > 0:
                tot += 1.0 / di[j]
    return tot / (len(nodes) * (len(nodes) - 1))


def _minmax(scores, eps=1e-12):
    if not scores:
        return {}
    v = list(scores.values())
    lo, hi = min(v), max(v)
    if hi - lo < eps:
        return {k: 0.0 for k in scores}
    return {k: float((x - lo) / (hi - lo + eps)) for k, x in scores.items()}


def _betweenness(gp, survivors, eps=1e-12):
    s = list(survivors)
    if len(s) < 3:
        return {n: 0.0 for n in s}
    h = gp.subgraph(s).copy()
    if h.number_of_edges() == 0:
        return {n: 0.0 for n in s}
    for u, v, d in h.edges(data=True):
        d["_c"] = 1.0 / max(float(d.get("weight", 0.0)), eps)
    return _minmax(nx.betweenness_centrality(h, weight="_c", normalized=True), eps)


def simulate(gp, gs, attacked, policy="NN", params=None, gamma=GAMMA, ne=False):
    """Cascade with built-in policies NN, SA, SLACK, BETW (set ne=True for efficiency)."""
    params = params or {}
    policy = policy.upper()
    active = set(gp.nodes())
    loads = {n: float(gp.nodes[n].get("L_t", 0.0)) for n in active}
    cap = {n: float(gp.nodes[n].get("C_i_star", np.inf)) for n in active}
    n0 = len(active); load0 = float(sum(loads.values())); eps = 1e-12
    steps = 0; lost = 0.0; failed_total = set()
    failed = (set(attacked) & active) | {n for n in active if loads[n] > cap[n]}
    while failed:
        failed &= active
        if not failed:
            break
        surv = active - failed
        newl = dict(loads); inc = {n: 0.0 for n in surv}
        betw = _betweenness(gp, surv, eps) if policy == "BETW" else {}
        for fn in failed:
            ld = float(loads.get(fn, 0.0)); newl[fn] = 0.0
            if ld <= 0:
                continue
            nb = [n for n in gp.neighbors(fn) if n in surv]
            if not nb:
                lost += ld
                continue
            tw = {}; den = 0.0
            for j in nb:
                wp = float(gp[fn][j].get("weight", 0.0))
                phi = float(params.get("phi", 1.0))
                if policy == "NN":
                    w = wp ** phi
                elif policy == "SA":
                    th = float(params.get("theta", 0.25))
                    ws = float(gs[fn][j]["weight"]) if gs.has_edge(fn, j) else 0.0
                    tj = float(gs.nodes[j].get("T_i", gp.nodes[j].get("T_i", 0.0)))
                    w = (wp ** phi) * ((gamma * ws + (1.0 - gamma) * tj + eps) ** th)
                elif policy == "SLACK":
                    a = float(params.get("alpha", 1.0))
                    w = (wp ** phi) * ((max(cap[j] - loads[j], 0.0) + eps) ** a)
                elif policy == "BETW":
                    kappa = float(params.get("kappa", 1.0))
                    floor = min(max(float(params.get("betw_floor", 0.05)), 1e-6), 1.0)
                    bcap = float(params.get("betw_cap", 20.0))
                    bias = max(betw.get(j, 0.0), floor) ** (-kappa)
                    if np.isfinite(bcap) and bcap > 0:
                        bias = min(bias, bcap)
                    w = (wp ** phi) * bias
                else:
                    raise ValueError(policy)
                tw[j] = w; den += w
            if den <= 0:
                for j in nb:
                    inc[j] += ld / len(nb)
            else:
                for j in nb:
                    inc[j] += ld * tw[j] / den
        for j, a in inc.items():
            newl[j] += a
        failed_total |= failed
        active = surv; loads = newl
        failed = {j for j in active if loads[j] > cap[j]}
        steps += 1
    cf = len(failed_total) / n0
    slr = 1.0 - lost / load0 if load0 > 0 else 1.0
    return {"CF": cf, "SLR": slr, "steps": steps,
            "NE": network_efficiency(gp, active) if ne else 0.0}


def simulate_kernel(gp, gs, attacked, kernel, rmin=1.0):
    """Cascade with a custom routing kernel(fn, j, wP, slack)->weight and optional
    acceptance reliability rho_j = rmin + (1-rmin) T_j (rmin<1 enables it)."""
    active = set(gp.nodes())
    loads = {n: float(gp.nodes[n]["L_t"]) for n in active}
    cap = {n: float(gp.nodes[n]["C_i_star"]) for n in active}
    n0 = len(active); load0 = float(sum(loads.values())); lost = 0.0; steps = 0; ft = set()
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
                lost += ld
                continue
            tw = {}; den = 0.0
            for j in nb:
                w = kernel(fn, j, float(gp[fn][j].get("weight", 0.0)), max(cap[j] - loads[j], 0.0))
                tw[j] = w; den += w
            for j in nb:
                d = ld / len(nb) if den <= 0 else ld * tw[j] / den
                if rmin < 1.0:
                    rho = rmin + (1.0 - rmin) * float(gs.nodes[j].get("T_i", 0.0))
                    inc[j] += d * rho; lost += d * (1.0 - rho)
                else:
                    inc[j] += d
        for j, a in inc.items():
            newl[j] += a
        ft |= failed; active = surv; loads = newl
        failed = {j for j in active if loads[j] > cap[j]}; steps += 1
    return {"CF": len(ft) / n0, "SLR": 1.0 - lost / load0 if load0 > 0 else 1.0, "steps": steps}


def physical_pagerank(gp):
    return nx.pagerank(gp, alpha=DAMPING, weight="weight")


def budget(gp, beta, trust):
    return float(sum(gp.nodes[n]["C_i"] * beta * float(trust.get(n, 0.0)) for n in gp.nodes()))


def apply_buffer(gp, gs, scores, total_budget):
    nodes = list(gp.nodes())
    s = {n: max(float(scores.get(n, 0.0)), 0.0) for n in nodes}
    z = sum(s.values()) or float(len(nodes))
    for n in nodes:
        cs = gp.nodes[n]["C_i"] + total_budget * s[n] / z
        gp.nodes[n]["C_i_star"] = cs
        gs.nodes[n]["C_i_star"] = cs
