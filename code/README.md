# Multiplex Socio-Technical Cascade Code

Reference implementation for the multiplex overload-cascade study on LBSN proxy
topologies (Gowalla, Brightkite): the layer-mixture PageRank relational signal, the
Social-Aware load-redistribution policy and its baselines, the cascade simulator,
and the capacity-controlled analyses. All figures and tables in the paper are
regenerated from this code.

## Layout

| File | Purpose |
|---|---|
| `model.py` | Core engine: graph loading, layer-mixture PageRank, cascade simulator (IDP/`NN`, Social-Aware, slack-aware, betweenness-aware), custom-kernel simulator, capacity-budget tools. |
| `figures.py` | Regenerates the base figures (`figures/`). |
| `tables.py` | Reproduces the base numeric tables. |
| `preprocess.py` | Builds the graphs from raw SNAP check-ins; `stats` prints the preprocessing/symmetry diagnostics; `verify` proves the explicit symmetrization is a no-op; default runs the graph-construction sensitivity analysis. |
| `stats_paired.py` | Paired-difference bootstrap CIs, paired permutation tests, TOST equivalence, interpolated critical thresholds, Gini/entropy. |
| `stats_report.py` | Paired comparisons + TOST for the headline claims, multi-allocation random buffer, interpolated `p_c` (RC1.4/RC2.3). |
| `factorial.py` | Full 5x5 capacity-placement x routing factorial + matched-concentration variant + matched-policy vulnerability (RC2.2); writes `factorial_<ds>.png`. |
| `reliability_indep.py` | Independent-reliability redesign of Section 4.5 (RC2.4); writes `reliability_<ds>.png`. |
| `synthetic_ensemble.py` | Synthetic multiplex ensemble varying overlap/degree-correlation/sparsity/size/density (RC2.7); writes `synthetic_ensemble.png`. |
| `robustness_extra.py` | Multilayer eigenvector-versatility centrality robustness (RC2.5) + adaptive-attack robustness (RC2.6). |
| `reliability_realizations.py` | Round-3 replication of the independent-reliability experiment over 20 further independent realizations of the latent reliability field and of its noisy estimate (panels (a)-(b) of Fig. 5; same 50 shared attacks; disjoint seeds). |
| `validate.py` | Sanity check: reproduces the published graph statistics and ablation means. |
| `data/` | Cached graphs (`<dataset>_G_physical.pkl`, `<dataset>_G_social.pkl`). |
| `logs/` | Text logs produced by the analysis scripts (`stats_report.py`, `factorial.py`, `reliability_indep.py`, `reliability_realizations.py`, `synthetic_ensemble.py`, `robustness_extra.py`, `residual_probe.py`, `tables.py`, `preprocess.py stats`): every number quoted in the paper's statistical sections can be found here. |

## Requirements

`python>=3.9`, `numpy`, `scipy`, `networkx`, `scikit-learn`, `pandas`, `matplotlib`.

## Usage

```bash
python validate.py                 # check the engine against published numbers
python reliability_realizations.py # round-3 replication of Section 4.5 over 20 realizations (~3 min)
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
  (phi-theta heatmap), `decomposition` (capacity-matched). (`alignment`/`conditional` are kept for
  reference only: superseded by `factorial.py`/`reliability_indep.py` and excluded
  from the default regeneration set.)
- `tables.py`: `context`, `ablation`, `spearman`, `matched_buffers`, `robustness`
  (per-cell paired diffs + bootstrap CIs + gamma sweep);
- `residual_probe.py`: exploratory positional probe of the matched-concentration
  Gowalla residual (Appendix D / Table 10);
  `preprocess.py`: `construction_sensitivity`.

Default operating point: eta=0.15, beta=2.5, theta=0.25, phi=1.0, lambda=0.7,
gamma=0.5, damping=0.85; Monte Carlo with a fixed seed (50 trials for the
capacity-controlled experiments, 30 for vulnerability/sensitivity, 20 for the
ablation; the targeted-hub benchmark is deterministic).
