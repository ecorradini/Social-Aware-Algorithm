# Multiplex Socio-Technical Cascade Code

Reference implementation for the multiplex overload-cascade study on LBSN proxy
topologies (Gowalla, Brightkite): the multiplex-PageRank relational signal, the
Social-Aware load-redistribution policy and its baselines, the cascade simulator,
and the capacity-controlled analyses. All figures and tables in the paper are
regenerated from this code.

## Layout

| File | Purpose |
|---|---|
| `model.py` | Core engine: graph loading, multiplex PageRank, cascade simulator (NN, Social-Aware, slack-aware, betweenness-aware), custom-kernel simulator, capacity-budget tools. |
| `figures.py` | Regenerates every figure (`figures/`). |
| `tables.py` | Reproduces every numeric table. |
| `preprocess.py` | Builds the graphs from raw SNAP check-ins and runs the graph-construction sensitivity analysis. |
| `validate.py` | Sanity check: reproduces the published graph statistics and ablation means. |
| `data/` | Cached graphs (`<dataset>_G_physical.pkl`, `<dataset>_G_social.pkl`). |

## Requirements

`python>=3.9`, `numpy`, `scipy`, `networkx`, `scikit-learn`, `pandas`, `matplotlib`.

## Usage

```bash
python validate.py                 # check the engine against published numbers
python figures.py                  # all figures, both datasets -> figures/
python figures.py gowalla          # one dataset
python tables.py                   # all tables, both datasets
```

The cached graphs in `data/` are sufficient for `figures.py`, `tables.py` and
`validate.py`. Physical edges are rebuilt from node coordinates at load time.

## Rebuilding from raw data (optional)

`preprocess.py` needs the raw SNAP files in `../<dataset>/`:
`loc-<dataset>_totalCheckins.txt` and `loc-<dataset>_edges.txt`
(`https://snap.stanford.edu/data/`).

```bash
python preprocess.py rebuild       # re-extract graphs -> data/*.pkl
python preprocess.py               # graph-construction sensitivity (radii, projection)
```

Preprocessing: San Francisco bounding box (lat [37.70, 37.81], lon [-122.52, -122.35]);
DBSCAN (haversine, ball-tree, eps = 0.2 km, min_samples = 4); physical edges within
5 km, weight 1/(dist+0.1), max-normalized; social edges projected to clusters by
mutual-friendship tie multiplicity, max-normalized.

## Figure / table map

- `figures.py`: `phase_transition`, `performance`, `vulnerability`, `sensitivity`
  (phi-theta heatmap), `decomposition` (capacity-matched), `alignment`, `conditional`.
- `tables.py`: `context`, `ablation`, `spearman`, `matched_buffers`, `robustness`;
  `preprocess.py`: `construction_sensitivity`.

Default operating point: eta=0.15, beta=2.5, theta=0.25, phi=1.0, lambda=0.7,
gamma=0.5, damping=0.85; Monte Carlo with a fixed seed (50 trials for the
capacity-controlled experiments, 30 for vulnerability/sensitivity, 20 for the
ablation; the targeted-hub benchmark is deterministic).
