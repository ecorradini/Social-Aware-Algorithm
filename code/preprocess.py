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


def build_graphs(dc, de, eps_km=0.2, radius_km=5.0, min_samples=4, social="weighted"):
    coords = np.radians(dc[["lat", "lon"]].values)
    labels = DBSCAN(eps=eps_km / KMR, min_samples=min_samples, algorithm="ball_tree", metric="haversine").fit(coords).labels_
    dc = dc.assign(node=labels)
    dn = dc[dc.node != -1].copy()
    if dn.node.nunique() < 5:
        return None
    cent = dn.groupby("node")[["lat", "lon"]].mean()
    upn = dn.groupby("user")["node"].apply(lambda x: x.mode().iloc[0]).to_dict()
    gp = nx.Graph(); gs = nx.DiGraph()
    for nid, row in cent.iterrows():
        gp.add_node(nid, pos=(row.lon, row.lat)); gs.add_node(nid, pos=(row.lon, row.lat))
    for _, r in de.iterrows():
        if r.u1 in upn and r.u2 in upn and upn[r.u1] != upn[r.u2]:
            a, b = upn[r.u1], upn[r.u2]
            if gs.has_edge(a, b):
                gs[a][b]["weight"] += 1
            else:
                gs.add_edge(a, b, weight=1)
    if social == "weighted":
        mx = max((d["weight"] for _, _, d in gs.edges(data=True)), default=1)
        for u, v, d in gs.edges(data=True):
            d["weight"] /= mx
    else:
        for u, v, d in gs.edges(data=True):
            d["weight"] = 1.0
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
        out[name] = float(np.mean(cf))
    return out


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
                  f"{d['NN_nobuf']:.3f} / {d['SLACK_unif']:.3f} / {d['SA']:.3f}")


if __name__ == "__main__":
    if "rebuild" in sys.argv:
        rebuild_cache()
    else:
        construction_sensitivity()
