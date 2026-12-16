# Global distribution of environmental epidemiology research

This repository contains Python scripts, analysis inputs, and results for Figures 3–5 of a study on the distribution of environmental epidemiology research. The analyses examine chemical–disease research networks, the spatial relationship between research attention and environmental and occupational disease burden, and factors associated with study counts.

## Repository structure

| Directory | Contents |
| --- | --- |
| [`code/`](code/) | Analysis scripts for Figures 3–5 |
| [`data/`](data/) | Network edge and node tables, disease burden and research attention data, spatial input, and Bayesian model input |
| [`results/Figure3/`](results/Figure3/) | Leiden community assignments, resolution and stability summaries, and module composition tables |
| [`results/Figure4/`](results/Figure4/) | Global Moran’s I, local spatial association results, a GeoPackage, and diagnostic plots |
| [`results/Figure5/`](results/Figure5/) | Bayesian coefficient summaries, model diagnostics, a forest plot, and research priority tables |

## Setup

Create and activate a Python virtual environment, then install the analysis dependencies.

```bash
python -m pip install numpy pandas igraph leidenalg scikit-learn openpyxl matplotlib geopandas shapely libpysal esda pymc arviz statsmodels
```

## Running the analyses

From the repository root, change into the script directory so that paths to the data and results resolve correctly.

```bash
cd code
```

### Figure 3 · Chemical–disease research network

```bash
python Figure3_leiden.py
```

The script uses the network edge and node tables to detect communities with the Leiden algorithm. It evaluates partition stability across resolutions and exports community assignments, module composition, and summaries of connections within and between modules.

### Figure 4 · Research attention and disease burden

```bash
python Figure4_research_attention_GBD_mismatich.py
python figure4_Moran_and_LISA.py
```

The first script sums the supplied 2023 environmental and occupational DALY rates by location, rescales the resulting burden scores, and subtracts the research attention index to obtain a mismatch score. It writes the burden and mismatch tables to `data/`.

The spatial script reads the separately supplied `data/research_burden_mismatch_index_map.csv`, which contains geometry and the mismatch values used in the spatial analysis. It calculates global Moran’s I and local indicators of spatial association (LISA) using row-standardized Queen contiguity weights and 9,999 permutations.

### Figure 5 · Bayesian models and research priorities

```bash
python Figure5_bayesian_analysis.py
python Figure5_prioirty.py
```

Both scripts read `data/bayesian.csv` and fit Bayesian negative binomial models for study counts. The Figure 5a script exports coefficient summaries, variance inflation factors, correlations, and a coefficient forest plot. The Figure 5b script calculates scores for structural research capacity, public health need, and current research attention, then uses these scores to identify exploratory research priorities.
