"""Sanity check: the engine reproduces the published graph statistics and the
four-way ablation means (uniform load, lambda=0.7, eta=0.14, beta=2.5, theta=0.25)."""
import random
import numpy as np
import model as M

REF = {
    "gowalla": dict(EP=7504, ES=108,
                    abl={"no_trust": 0.761968, "cap_only": 0.714362,
                         "redist_only": 0.952128, "full": 0.333511}),
    "brightkite": dict(EP=4679, ES=76,
                       abl={"no_trust": 0.950347, "cap_only": 0.714583,
                            "redist_only": 0.948611, "full": 0.429514}),
}
MECH = {"no_trust": ("NN", 0.0, {"phi": 1.0}),
        "cap_only": ("NN", 2.5, {"phi": 1.0}),
        "redist_only": ("SA", 0.0, {"phi": 1.0, "theta": 0.25}),
        "full": ("SA", 2.5, {"phi": 1.0, "theta": 0.25})}

for ds, ref in REF.items():
    gp, gs = M.load_graphs(ds)
    M.compute_trust(gp, gs, 0.7)
    print(f"\n{ds}: |E^P|={gp.number_of_edges()} (ref {ref['EP']}) | "
          f"|E^S|={gs.number_of_edges()} (ref {ref['ES']})")
    M.initialize(gp, gs, eta=0.15, beta=2.5, load_mode="uniform")
    cstar = [gp.nodes[n]["C_i_star"] for n in gp.nodes()]
    print(f"   C* median={np.median(cstar):.3f} (expected ~116)")
    random.seed(42); nodes = list(gp.nodes()); k = max(2, int(0.05 * len(nodes)))
    attacks = [random.sample(nodes, k) for _ in range(20)]
    for name, (pol, beta, par) in MECH.items():
        cfs = []
        for att in attacks:
            M.initialize(gp, gs, eta=0.14, beta=beta, load_mode="uniform")
            cfs.append(M.simulate(gp, gs, att, policy=pol, params=par)["CF"])
        mine, exp = float(np.mean(cfs)), ref["abl"][name]
        print(f"   {name:12s} {mine:.6f} vs {exp:.6f}  {'OK' if abs(mine-exp)<0.02 else 'MISMATCH'}")
