"""Build the multiplex proxy graphs from raw SNAP LBSN check-ins and friendship
edges, and run the graph-construction sensitivity analysis.

Raw files (not shipped; download from SNAP) expected as:
  <dataset>/loc-<dataset>_totalCheckins.txt   (user, time, lat, lon, loc_id)
  <dataset>/loc-<dataset>_edges.txt           (user1, user2)
"""
import os
import sys
import pickle
import random
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import haversine_distances
import model as M

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SF = dict(lat_min=37.70, lat_max=37.81, lon_min=-122.52, lon_max=-122.35)
KMR = 6371.0088
EARTH = 6371.0
DATASETS = {"gowalla": 7, "brightkite": 6}


def load_sf(dataset):
    base = os.path.join(ROOT, dataset)
    dc = pd.read_csv(os.path.join(base, f"loc-{dataset}_totalCheckins.txt"), sep="\t",
                     header=None, names=["user", "time", "lat", "lon", "loc"], usecols=["user", "lat", "lon"])
    dc = dc[(dc.lat >= SF["lat_min"]) & (dc.lat <= SF["lat_max"]) &
            (dc.lon >= SF["lon_min"]) & (dc.lon <= SF["lon_max"])].copy()
    de = pd.read_csv(os.path.join(base, f"loc-{dataset}_edges.txt"), sep="\t", header=None, names=["u1", "u2"])
    users = set(dc.user.unique())
    de = de[de.u1.isin(users) & de.u2.isin(users)]
    return dc, de


def build_graphs(dc, de, eps_km=0.2, radius_km=5.0, min_samples=4, social="weighted",
                 with_stats=False):
    coords = np.radians(dc[["lat", "lon"]].values)
    labels = DBSCAN(eps=eps_km / KMR, min_samples=min_samples, algorithm="ball_tree", metric="haversine").fit(coords).labels_
    dc = dc.assign(node=labels)
    dn = dc[dc.node != -1].copy()
    if dn.node.nunique() < 5:
        return None
    cent = dn.groupby("node")[["lat", "lon"]].mean()
    # Each user is assigned to its MODAL (most-frequent) non-noise cluster; ties are
    # broken to the lowest cluster id (pandas .mode() returns sorted values, .iloc[0]).
    upn = dn.groupby("user")["node"].apply(lambda x: x.mode().iloc[0]).to_dict()
    gp = nx.Graph(); gs = nx.DiGraph()
    for nid, row in cent.iterrows():
        gp.add_node(nid, pos=(row.lon, row.lat)); gs.add_node(nid, pos=(row.lon, row.lat))
    n_unmapped = 0; n_intra = 0; n_inter_records = 0
    for _, r in de.iterrows():
        if r.u1 not in upn or r.u2 not in upn:      # at least one endpoint is a noise-only user
            n_unmapped += 1
            continue
        if upn[r.u1] == upn[r.u2]:                  # intra-cluster tie -> self-loop, discarded
            n_intra += 1
            continue
        a, b = upn[r.u1], upn[r.u2]
        n_inter_records += 1
        if gs.has_edge(a, b):
            gs[a][b]["weight"] += 1
        else:
            gs.add_edge(a, b, weight=1)
    # Genuine reciprocity check on the DIRECTED projection, measured BEFORE any
    # symmetrization (so the reported reciprocal-edge fraction is not tautological).
    _arcs_pre = gs.number_of_edges()
    _recip_pre = sum(1 for a, b in gs.edges() if gs.has_edge(b, a))
    _wsym_pre = sum(1 for a, b, d in gs.edges(data=True)
                    if gs.has_edge(b, a) and abs(gs[b][a]["weight"] - d["weight"]) < 1e-9)
    # Explicit symmetrization (defensive). The source friendship relation is mutual, and
    # the raw SNAP edge files list every tie in both directions (u->v and v->u), so gs is
    # already symmetric; we nonetheless reconcile each unordered pair to a single
    # undirected multiplicity written to both arcs, and assert symmetry. This is a
    # verified no-op on the SNAP data (see verify_cache) but makes the code correct even
    # if a future raw file listed each friendship only once.
    for a, b in list(gs.edges()):
        w = max(gs[a][b]["weight"], gs[b][a]["weight"] if gs.has_edge(b, a) else 0.0)
        gs.add_edge(a, b, weight=w); gs.add_edge(b, a, weight=w)
    for a, b, d in gs.edges(data=True):
        assert gs.has_edge(b, a) and abs(gs[b][a]["weight"] - d["weight"]) < 1e-9, \
            "social layer is not symmetric after symmetrization"
    if social == "weighted":
        mx = max((d["weight"] for _, _, d in gs.edges(data=True)), default=1)
        for u, v, d in gs.edges(data=True):
            d["weight"] /= mx
    else:
        for u, v, d in gs.edges(data=True):
            d["weight"] = 1.0
    if with_stats:
        from collections import Counter
        upc = np.array(sorted(Counter(upn.values()).values())) if upn else np.array([0])
        arcs = gs.number_of_edges()
        _stats = dict(
            users_sf=int(dc.user.nunique()), users_clustered=len(upn),
            users_discarded_noise=int(dc.user.nunique()) - len(upn),
            n_clusters=gp.number_of_nodes(),
            users_per_cluster_min=int(upc.min()), users_per_cluster_med=float(np.median(upc)),
            users_per_cluster_mean=round(float(upc.mean()), 2), users_per_cluster_max=int(upc.max()),
            tie_records_sf=len(de), ties_undirected=len(de) // 2,
            ties_dropped_unmapped=n_unmapped, ties_dropped_intra_cluster=n_intra,
            tie_records_inter_cluster=n_inter_records,
            social_arcs=arcs, social_undirected_edges=arcs // 2,
            reciprocal_pct_presym=round(100.0 * _recip_pre / _arcs_pre, 2) if _arcs_pre else 100.0,
            weight_symmetric_presym=f"{_wsym_pre}/{_arcs_pre}",
            reciprocal_pct=round(100.0 * _recip_pre / _arcs_pre, 2) if _arcs_pre else 100.0,
            social_isolates=sum(1 for n in gs.nodes() if gs.degree(n) == 0),
        )
    nodes = list(gp.nodes())
    cr = [[np.radians(gp.nodes[n]["pos"][1]), np.radians(gp.nodes[n]["pos"][0])] for n in nodes]
    D = haversine_distances(cr, cr) * EARTH
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            if D[i, j] <= radius_km:
                gp.add_edge(nodes[i], nodes[j], weight=1.0 / (D[i, j] + 0.1))
    mx = max((d["weight"] for _, _, d in gp.edges(data=True)), default=1.0)
    for u, v, d in gp.edges(data=True):
        d["weight"] /= mx
    if with_stats:
        _stats["phys_edges"] = gp.number_of_edges()
        return gp, gs, _stats
    return gp, gs


def rebuild_cache():
    for ds in DATASETS:
        dc, de = load_sf(ds)
        gp, gs = build_graphs(dc, de)
        # store node-only physical graph (edges are rebuilt from positions at load time)
        gp_nodes = nx.Graph(); gp_nodes.add_nodes_from(gp.nodes(data=True))
        with open(os.path.join(M.DATA_DIR, f"{ds}_G_physical.pkl"), "wb") as f:
            pickle.dump(gp_nodes, f)
        with open(os.path.join(M.DATA_DIR, f"{ds}_G_social.pkl"), "wb") as f:
            pickle.dump(gs, f)
        print(f"{ds}: {gp.number_of_nodes()} nodes, |E^P|={gp.number_of_edges()}, |E^S|={gs.number_of_edges()} (SF check-ins={len(dc)}, ties={len(de)})")


def _ci(x):
    x = np.asarray(x, float)
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0)


def _decomp(gp, gs):
    trust = M.compute_trust(gp, gs); nodes = list(gp.nodes()); uni = {n: 1.0 for n in nodes}
    random.seed(42); atk = [random.sample(nodes, max(2, int(0.05 * len(nodes)))) for _ in range(30)]
    M.initialize(gp, gs, eta=0.15, beta=2.5); B = M.budget(gp, 2.5, trust)
    out = {}
    for name, sc, pol, par in [("NN_nobuf", None, "NN", {"phi": 1.0}),
                               ("SLACK_unif", uni, "SLACK", {"phi": 1.0, "alpha": 1.0}),
                               ("SA", dict(trust), "SA", {"phi": 1.0, "theta": 0.25})]:
        cf = []
        for att in atk:
            M.initialize(gp, gs, eta=0.15, beta=0.0)
            if sc is not None:
                M.apply_buffer(gp, gs, sc, B)
            cf.append(M.simulate(gp, gs, att, pol, par)["CF"])
        out[name] = _ci(cf)  # (mean, 95% CI half-width) over 30 trials
    return out


def report_preprocessing():
    """Print the preprocessing transparency statistics requested in review (unique users,
    users/cluster, discarded users, discarded intra-cluster ties, reciprocal-edge %,
    social isolates) for both datasets, at the baseline construction."""
    for ds in DATASETS:
        dc, de = load_sf(ds)
        gp, gs, st = build_graphs(dc, de, with_stats=True)
        print(f"\n[{ds}] preprocessing statistics (eps=0.2 km, min_samples=4, r=5 km)")
        for k, v in st.items():
            print(f"  {k:26s} {v}")


def verify_cache():
    """Prove the explicit symmetrization is a no-op: rebuild the social graph and check it
    is byte-for-byte identical (edge set + weights) to the shipped cached pickle, and that
    both are exactly symmetric. Does NOT overwrite the cached files."""
    for ds in DATASETS:
        dc, de = load_sf(ds)
        gp, gs = build_graphs(dc, de)
        with open(os.path.join(M.DATA_DIR, f"{ds}_G_social.pkl"), "rb") as f:
            gs_old = pickle.load(f)
        e_new = {(a, b): round(float(d["weight"]), 12) for a, b, d in gs.edges(data=True)}
        e_old = {(a, b): round(float(d["weight"]), 12) for a, b, d in gs_old.edges(data=True)}
        sym_new = all(gs.has_edge(b, a) and abs(gs[b][a]["weight"] - d["weight"]) < 1e-12
                      for a, b, d in gs.edges(data=True))
        sym_old = all(gs_old.has_edge(b, a) and abs(gs_old[b][a]["weight"] - d["weight"]) < 1e-12
                      for a, b, d in gs_old.edges(data=True))
        print(f"[{ds}] rebuilt |arcs|={gs.number_of_edges()} cached |arcs|={gs_old.number_of_edges()} | "
              f"identical(rebuilt==cached)={e_new == e_old} | symmetric rebuilt={sym_new} cached={sym_old}")


def construction_sensitivity():
    variants = [("eps=0.2,r=5", 0.2, 5, "weighted"), ("eps=0.1,r=5", 0.1, 5, "weighted"),
                ("eps=0.4,r=5", 0.4, 5, "weighted"), ("eps=0.2,r=2", 0.2, 2, "weighted"),
                ("eps=0.2,r=8", 0.2, 8, "weighted"), ("eps=0.2,r=5,binary", 0.2, 5, "binary")]
    for ds in DATASETS:
        dc, de = load_sf(ds)
        print(f"\n[{ds}] construction sensitivity (CF: NN_nobuf / SLACK_unif / SA):")
        for tag, eps, r, soc in variants:
            built = build_graphs(dc, de, eps_km=eps, radius_km=r, social=soc)
            if built is None:
                print(f"  {tag}: degenerate"); continue
            gp, gs = built
            d = _decomp(gp, gs)
            print(f"  {tag}: |N|={gp.number_of_nodes()} |E^P|={gp.number_of_edges()} "
                  f"kbar={np.mean([x for _,x in gp.degree()]):.1f} -> "
                  f"{d['NN_nobuf'][0]:.3f}+/-{d['NN_nobuf'][1]:.3f} / "
                  f"{d['SLACK_unif'][0]:.3f}+/-{d['SLACK_unif'][1]:.3f} / "
                  f"{d['SA'][0]:.3f}+/-{d['SA'][1]:.3f}")


if __name__ == "__main__":
    if "rebuild" in sys.argv:
        rebuild_cache()
    elif "stats" in sys.argv:
        report_preprocessing()
    elif "verify" in sys.argv:
        verify_cache()
    else:
        construction_sensitivity()
