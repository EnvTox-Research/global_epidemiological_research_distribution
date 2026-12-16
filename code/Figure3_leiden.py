"""
Figure 3 | Leiden community detection of the chemical–disease network

Workflow
--------
1. Read and validate network data
2. Build the weighted bipartite network
3. Scan a broad range of Leiden resolution parameters
4. Evaluate partition stability across a fine resolution range
5. Run the final resolution repeatedly and select a representative partition
6. Assign modules M1, M2, ... according to decreasing module size
7. Characterize chemical and disease composition within modules
8. Quantify within-module and cross-module associations
9. Aggregate chemical categories representing <5% of a module into "Others"

Input files
-----------
../data/leiden_input.tsv
../data/network_nodes.tsv

Output directory
----------------
../results/Figure3/

Network assumptions
-------------------
source = Chemical
target = Disease
log_degree = edge weight used for Leiden community detection
n_evidence = number of evidence records supporting each association
"""

# ============================================================
# 1. Packages
# ============================================================

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import igraph as ig
import leidenalg

from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
)


# ============================================================
# 2. Project paths
# ============================================================

# This script is located in:
# epidemiology_manuscript/code/Figure3_leiden.py

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent

DATA_DIR = PROJECT_DIR / "data"
RESULT_DIR = PROJECT_DIR / "results" / "Figure3"

EDGE_FILE = DATA_DIR / "leiden_input.tsv"
NODE_FILE = DATA_DIR / "network_nodes.tsv"

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 3. Analysis parameters
# ============================================================

WEIGHT_COL = "log_degree"

RANDOM_SEED = 12345

BROAD_RESOLUTIONS = [
    0.25,
    0.35,
    0.50,
    0.65,
    0.80,
    1.00,
    1.25,
    1.50,
    2.00,
]

FINE_RESOLUTIONS = [
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
    1.00,
    1.05,
    1.10,
]

STABILITY_RUNS = 50

# Resolution retained for the manuscript analysis
FINAL_RESOLUTION = 0.80

FINAL_RUNS = 100

# Chemical categories contributing <5% within a module
# are aggregated into "Others"
MIN_MODULE_PERCENTAGE = 5.0


# ============================================================
# 4. Utility functions
# ============================================================

def module_sort_key(module):
    """Return numeric part of module labels such as M1, M2, ..."""
    return int(str(module).replace("M", ""))


def run_leiden(graph, resolution, seed):
    """
    Run weighted Leiden community detection using the
    RBConfigurationVertexPartition objective.
    """

    return leidenalg.find_partition(
        graph,
        leidenalg.RBConfigurationVertexPartition,
        weights=graph.es["weight"],
        resolution_parameter=resolution,
        seed=seed,
    )


def community_size_statistics(membership, n_nodes):
    """Calculate basic module-size statistics."""

    sizes = (
        pd.Series(membership)
        .value_counts()
        .sort_values(ascending=False)
    )

    return {
        "n_communities": len(sizes),
        "largest_size": int(sizes.iloc[0]),
        "largest_fraction": float(
            sizes.iloc[0] / n_nodes
        ),
        "smallest_size": int(sizes.iloc[-1]),
        "singletons": int(
            sizes.eq(1).sum()
        ),
        "communities_le_3": int(
            sizes.le(3).sum()
        ),
    }


# ============================================================
# 5. Read and validate input data
# ============================================================

def read_input_data():

    print("\n" + "=" * 70)
    print("READ INPUT DATA")
    print("=" * 70)

    if not EDGE_FILE.exists():
        raise FileNotFoundError(
            f"Network edge file not found:\n{EDGE_FILE}"
        )

    if not NODE_FILE.exists():
        raise FileNotFoundError(
            f"Node annotation file not found:\n{NODE_FILE}"
        )

    edges = pd.read_csv(
        EDGE_FILE,
        sep="\t",
    )

    nodes = pd.read_csv(
        NODE_FILE,
        sep="\t",
    )

    required_edge_cols = [
        "source",
        "target",
        WEIGHT_COL,
        "n_evidence",
    ]

    required_node_cols = [
        "node_id",
        "node_type",
        "category",
        "system",
    ]

    missing_edge_cols = [
        col
        for col in required_edge_cols
        if col not in edges.columns
    ]

    missing_node_cols = [
        col
        for col in required_node_cols
        if col not in nodes.columns
    ]

    if missing_edge_cols:
        raise ValueError(
            "Missing columns in leiden_input.tsv: "
            f"{missing_edge_cols}"
        )

    if missing_node_cols:
        raise ValueError(
            "Missing columns in network_nodes.tsv: "
            f"{missing_node_cols}"
        )

    # --------------------------------------------------------
    # Clean network columns
    # --------------------------------------------------------

    edges["source"] = (
        edges["source"]
        .astype(str)
        .str.strip()
    )

    edges["target"] = (
        edges["target"]
        .astype(str)
        .str.strip()
    )

    edges[WEIGHT_COL] = pd.to_numeric(
        edges[WEIGHT_COL],
        errors="coerce",
    )

    edges["n_evidence"] = pd.to_numeric(
        edges["n_evidence"],
        errors="coerce",
    )

    # Remove incomplete network records
    edges = (
        edges
        .dropna(
            subset=[
                "source",
                "target",
                WEIGHT_COL,
                "n_evidence",
            ]
        )
        .copy()
        .reset_index(drop=True)
    )

    # Negative weights are not allowed
    if (edges[WEIGHT_COL] < 0).any():
        raise ValueError(
            f"{WEIGHT_COL} contains negative values."
        )

    if np.isclose(
        edges[WEIGHT_COL].sum(),
        0,
    ):
        raise ValueError(
            f"All {WEIGHT_COL} values are zero."
        )

    # --------------------------------------------------------
    # Duplicate association check
    # --------------------------------------------------------

    duplicated_edges = edges.duplicated(
        subset=[
            "source",
            "target",
        ],
        keep=False,
    )

    n_duplicate_rows = int(
        duplicated_edges.sum()
    )

    if n_duplicate_rows > 0:

        duplicated_table = (
            edges.loc[
                duplicated_edges,
                [
                    "source",
                    "target",
                    WEIGHT_COL,
                    "n_evidence",
                ],
            ]
            .sort_values(
                [
                    "source",
                    "target",
                ]
            )
        )

        duplicated_table.to_csv(
            RESULT_DIR
            / "Figure3_duplicate_edge_check.tsv",
            sep="\t",
            index=False,
        )

        raise ValueError(
            "Duplicated chemical–disease edges were detected. "
            "See Figure3_duplicate_edge_check.tsv."
        )

    # --------------------------------------------------------
    # Clean node annotation
    # --------------------------------------------------------

    nodes["node_id"] = (
        nodes["node_id"]
        .astype(str)
        .str.strip()
    )

    nodes["node_type"] = (
        nodes["node_type"]
        .astype(str)
        .str.strip()
    )

    if nodes["node_id"].duplicated().any():
        raise ValueError(
            "Duplicated node_id values were detected "
            "in network_nodes.tsv."
        )

    print("Network associations:", len(edges))
    print("Node annotations:", len(nodes))

    return edges, nodes


# ============================================================
# 6. Build weighted network
# ============================================================

def build_network(edges):

    print("\n" + "=" * 70)
    print("BUILD WEIGHTED NETWORK")
    print("=" * 70)

    chemicals = sorted(
        edges["source"].unique()
    )

    diseases = sorted(
        edges["target"].unique()
    )

    # Ensure chemical and disease names are unambiguous
    overlapping_names = (
        set(chemicals)
        &
        set(diseases)
    )

    if overlapping_names:
        raise ValueError(
            "Some names occur as both chemicals and diseases: "
            f"{sorted(overlapping_names)}"
        )

    node_names = (
        chemicals
        +
        diseases
    )

    node_index = {
        node: i
        for i, node
        in enumerate(node_names)
    }

    edge_list = [
        (
            node_index[source],
            node_index[target],
        )
        for source, target
        in zip(
            edges["source"],
            edges["target"],
        )
    ]

    weights = (
        edges[WEIGHT_COL]
        .astype(float)
        .tolist()
    )

    graph = ig.Graph(
        n=len(node_names),
        edges=edge_list,
        directed=False,
    )

    graph.vs["name"] = node_names

    graph.vs["node_type"] = [
        "Chemical"
        if node in set(chemicals)
        else "Disease"
        for node in node_names
    ]

    graph.es["weight"] = weights

    print("Nodes:", graph.vcount())
    print("  Chemicals:", len(chemicals))
    print("  Diseases:", len(diseases))
    print("Edges:", graph.ecount())
    print(
        "Connected components:",
        len(graph.connected_components()),
    )

    print(
        f"{WEIGHT_COL} range:",
        round(
            min(weights),
            4,
        ),
        "to",
        round(
            max(weights),
            4,
        ),
    )

    return (
        graph,
        node_names,
        chemicals,
        diseases,
    )


# ============================================================
# 7. Broad resolution scan
# ============================================================

def broad_resolution_scan(graph):

    results = []

    for resolution in BROAD_RESOLUTIONS:

        partition = run_leiden(
            graph,
            resolution=resolution,
            seed=RANDOM_SEED,
        )

        membership = partition.membership

        stats = community_size_statistics(
            membership,
            graph.vcount(),
        )

        modularity = graph.modularity(
            membership,
            weights=graph.es["weight"],
        )

        results.append(
            {
                "resolution":
                    resolution,

                "n_communities":
                    stats["n_communities"],

                "modularity":
                    modularity,

                "largest_size":
                    stats["largest_size"],

                "largest_fraction":
                    stats["largest_fraction"],

                "smallest_size":
                    stats["smallest_size"],

                "singletons":
                    stats["singletons"],

                "communities_le_3":
                    stats["communities_le_3"],
            }
        )

    scan_df = pd.DataFrame(
        results
    )

    print("\n" + "=" * 90)
    print("BROAD RESOLUTION SCAN")
    print("=" * 90)

    print(
        scan_df
        .round(4)
        .to_string(index=False)
    )

    scan_df.to_csv(
        RESULT_DIR
        / "Figure3_Leiden_resolution_scan.tsv",
        sep="\t",
        index=False,
    )

    return scan_df


# ============================================================
# 8. Resolution stability analysis
# ============================================================

def resolution_stability_analysis(graph):

    summary_results = []

    for resolution in FINE_RESOLUTIONS:

        memberships = []
        n_communities = []
        largest_fractions = []
        smallest_sizes = []
        modularities = []

        # ----------------------------------------------------
        # Repeated Leiden runs
        # ----------------------------------------------------

        for seed in range(
            1,
            STABILITY_RUNS + 1,
        ):

            partition = run_leiden(
                graph,
                resolution=resolution,
                seed=seed,
            )

            membership = (
                partition.membership
            )

            memberships.append(
                membership
            )

            stats = (
                community_size_statistics(
                    membership,
                    graph.vcount(),
                )
            )

            n_communities.append(
                stats["n_communities"]
            )

            largest_fractions.append(
                stats["largest_fraction"]
            )

            smallest_sizes.append(
                stats["smallest_size"]
            )

            modularities.append(
                graph.modularity(
                    membership,
                    weights=graph.es["weight"],
                )
            )

        # ----------------------------------------------------
        # Pairwise ARI and NMI
        # ----------------------------------------------------

        ari_values = []
        nmi_values = []

        for i, j in combinations(
            range(STABILITY_RUNS),
            2,
        ):

            ari_values.append(
                adjusted_rand_score(
                    memberships[i],
                    memberships[j],
                )
            )

            nmi_values.append(
                normalized_mutual_info_score(
                    memberships[i],
                    memberships[j],
                )
            )

        summary_results.append(
            {
                "resolution":
                    resolution,

                "median_n_communities":
                    np.median(
                        n_communities
                    ),

                "min_n_communities":
                    np.min(
                        n_communities
                    ),

                "max_n_communities":
                    np.max(
                        n_communities
                    ),

                "mean_modularity":
                    np.mean(
                        modularities
                    ),

                "mean_ARI":
                    np.mean(
                        ari_values
                    ),

                "median_ARI":
                    np.median(
                        ari_values
                    ),

                "mean_NMI":
                    np.mean(
                        nmi_values
                    ),

                "median_NMI":
                    np.median(
                        nmi_values
                    ),

                "mean_largest_fraction":
                    np.mean(
                        largest_fractions
                    ),

                "median_smallest_size":
                    np.median(
                        smallest_sizes
                    ),
            }
        )

    stability_df = pd.DataFrame(
        summary_results
    )

    print("\n" + "=" * 110)
    print("LEIDEN RESOLUTION STABILITY ANALYSIS")
    print("=" * 110)

    print(
        stability_df
        .round(4)
        .to_string(index=False)
    )

    stability_df.to_csv(
        RESULT_DIR
        / "Figure3_Leiden_resolution_stability.tsv",
        sep="\t",
        index=False,
    )

    return stability_df


# ============================================================
# 9. Final repeated Leiden analysis
# ============================================================

def select_representative_partition(graph):

    print("\n" + "=" * 70)
    print("FINAL LEIDEN PARTITION")
    print("=" * 70)

    memberships = []

    for seed in range(
        1,
        FINAL_RUNS + 1,
    ):

        partition = run_leiden(
            graph,
            resolution=FINAL_RESOLUTION,
            seed=seed,
        )

        memberships.append(
            partition.membership
        )

    # --------------------------------------------------------
    # Pairwise ARI matrix
    # --------------------------------------------------------

    ari_matrix = np.eye(
        FINAL_RUNS
    )

    for i, j in combinations(
        range(FINAL_RUNS),
        2,
    ):

        ari = adjusted_rand_score(
            memberships[i],
            memberships[j],
        )

        ari_matrix[i, j] = ari
        ari_matrix[j, i] = ari

    # Mean ARI of each run to all other runs
    mean_ari = (
        ari_matrix.sum(axis=1) - 1
    ) / (
        FINAL_RUNS - 1
    )

    best_index = int(
        np.argmax(mean_ari)
    )

    best_seed = (
        best_index + 1
    )

    best_membership = (
        memberships[best_index]
    )

    run_stability_df = pd.DataFrame(
        {
            "seed":
                np.arange(
                    1,
                    FINAL_RUNS + 1,
                ),

            "mean_ARI_to_other_runs":
                mean_ari,
        }
    )

    run_stability_df.to_csv(
        RESULT_DIR
        / "Figure3_Leiden_final_run_stability.tsv",
        sep="\t",
        index=False,
    )

    print(
        "Resolution:",
        FINAL_RESOLUTION,
    )

    print(
        "Number of runs:",
        FINAL_RUNS,
    )

    print(
        "Representative seed:",
        best_seed,
    )

    print(
        "Mean ARI to other runs:",
        round(
            mean_ari[best_index],
            4,
        ),
    )

    return (
        best_membership,
        best_seed,
        mean_ari[best_index],
    )


# ============================================================
# 10. Assign module labels
# ============================================================

def create_membership_table(
    node_names,
    chemicals,
    best_membership,
):

    membership_df = pd.DataFrame(
        {
            "node_id":
                node_names,

            "community_raw":
                best_membership,
        }
    )

    chemical_set = set(
        chemicals
    )

    membership_df["node_type"] = np.where(
        membership_df["node_id"].isin(
            chemical_set
        ),
        "Chemical",
        "Disease",
    )

    # --------------------------------------------------------
    # Reorder communities by decreasing module size
    #
    # Largest module = M1
    # Second largest = M2
    # ...
    # --------------------------------------------------------

    size_table = (
        membership_df
        .groupby(
            "community_raw"
        )
        .size()
        .reset_index(
            name="total_nodes"
        )
        .sort_values(
            [
                "total_nodes",
                "community_raw",
            ],
            ascending=[
                False,
                True,
            ],
        )
        .reset_index(drop=True)
    )

    size_table["community"] = [
        f"M{i + 1}"
        for i in range(
            len(size_table)
        )
    ]

    community_mapping = dict(
        zip(
            size_table[
                "community_raw"
            ],
            size_table[
                "community"
            ],
        )
    )

    membership_df["community"] = (
        membership_df[
            "community_raw"
        ]
        .map(
            community_mapping
        )
    )

    community_summary = (
        membership_df
        .groupby(
            "community"
        )
        .agg(
            total_nodes=(
                "node_id",
                "count",
            ),

            chemicals=(
                "node_type",
                lambda x:
                    (x == "Chemical").sum(),
            ),

            diseases=(
                "node_type",
                lambda x:
                    (x == "Disease").sum(),
            ),
        )
        .reset_index()
    )

    community_summary = (
        community_summary
        .sort_values(
            "community",
            key=lambda x:
                x.str.extract(
                    r"(\d+)"
                )[0].astype(int),
        )
        .reset_index(drop=True)
    )

    print("\n" + "=" * 70)
    print("COMMUNITY SUMMARY")
    print("=" * 70)

    print(
        community_summary
        .to_string(index=False)
    )

    return (
        membership_df,
        community_summary,
    )


# ============================================================
# 11. Annotate modules and summarize composition
# ============================================================

def characterize_modules(
    membership_df,
    node_annotations,
    edges,
):

    # --------------------------------------------------------
    # Merge community assignment with node annotations
    # --------------------------------------------------------

    node_info = membership_df.merge(
        node_annotations[
            [
                "node_id",
                "node_type",
                "category",
                "system",
            ]
        ],
        on=[
            "node_id",
            "node_type",
        ],
        how="left",
        validate="one_to_one",
    )

    # --------------------------------------------------------
    # Annotation quality control
    # --------------------------------------------------------

    chemical_missing = (
        (
            node_info["node_type"]
            == "Chemical"
        )
        &
        (
            node_info["category"]
            .isna()
        )
    )

    disease_missing = (
        (
            node_info["node_type"]
            == "Disease"
        )
        &
        (
            node_info["system"]
            .isna()
        )
    )

    if chemical_missing.any():

        missing = (
            node_info.loc[
                chemical_missing,
                "node_id",
            ]
            .tolist()
        )

        raise ValueError(
            "Missing chemical categories for: "
            f"{missing}"
        )

    if disease_missing.any():

        missing = (
            node_info.loc[
                disease_missing,
                "node_id",
            ]
            .tolist()
        )

        raise ValueError(
            "Missing disease systems for: "
            f"{missing}"
        )

    # --------------------------------------------------------
    # Chemical composition
    # --------------------------------------------------------

    chemical_info = node_info[
        node_info["node_type"]
        == "Chemical"
    ].copy()

    chemical_composition = (
        chemical_info
        .groupby(
            [
                "community",
                "category",
            ],
            dropna=False,
        )
        .size()
        .reset_index(
            name="n_chemicals"
        )
    )

    chemical_composition[
        "chemical_fraction"
    ] = (
        chemical_composition[
            "n_chemicals"
        ]
        /
        chemical_composition
        .groupby(
            "community"
        )[
            "n_chemicals"
        ]
        .transform("sum")
    )

    chemical_composition[
        "rank"
    ] = (
        chemical_composition
        .groupby(
            "community"
        )[
            "n_chemicals"
        ]
        .rank(
            method="first",
            ascending=False,
        )
        .astype(int)
    )

    # --------------------------------------------------------
    # Disease composition
    # --------------------------------------------------------

    disease_info = node_info[
        node_info["node_type"]
        == "Disease"
    ].copy()

    disease_composition = (
        disease_info
        .groupby(
            [
                "community",
                "system",
            ],
            dropna=False,
        )
        .size()
        .reset_index(
            name="n_diseases"
        )
    )

    disease_composition[
        "disease_fraction"
    ] = (
        disease_composition[
            "n_diseases"
        ]
        /
        disease_composition
        .groupby(
            "community"
        )[
            "n_diseases"
        ]
        .transform("sum")
    )

    disease_composition[
        "rank"
    ] = (
        disease_composition
        .groupby(
            "community"
        )[
            "n_diseases"
        ]
        .rank(
            method="first",
            ascending=False,
        )
        .astype(int)
    )

    # --------------------------------------------------------
    # Add modules to network edges
    # --------------------------------------------------------

    community_map = dict(
        zip(
            membership_df[
                "node_id"
            ],
            membership_df[
                "community"
            ],
        )
    )

    edge_modules = edges.copy()

    edge_modules[
        "source_community"
    ] = (
        edge_modules[
            "source"
        ]
        .map(
            community_map
        )
    )

    edge_modules[
        "target_community"
    ] = (
        edge_modules[
            "target"
        ]
        .map(
            community_map
        )
    )

    if (
        edge_modules[
            [
                "source_community",
                "target_community",
            ]
        ]
        .isna()
        .any()
        .any()
    ):
        raise ValueError(
            "Some network nodes could not be mapped "
            "to a Leiden community."
        )

    edge_modules[
        "within_module"
    ] = (
        edge_modules[
            "source_community"
        ]
        ==
        edge_modules[
            "target_community"
        ]
    )

    # --------------------------------------------------------
    # Within-module evidence
    # --------------------------------------------------------

    internal_edges = (
        edge_modules[
            edge_modules[
                "within_module"
            ]
        ]
        .copy()
    )

    internal_summary = (
        internal_edges
        .groupby(
            "source_community"
        )
        .agg(
            internal_associations=(
                "source",
                "size",
            ),

            internal_evidence=(
                "n_evidence",
                "sum",
            ),

            median_evidence=(
                "n_evidence",
                "median",
            ),

            mean_evidence=(
                "n_evidence",
                "mean",
            ),
        )
        .reset_index()
        .rename(
            columns={
                "source_community":
                    "community"
            }
        )
    )

    # --------------------------------------------------------
    # Cross-module associations
    # --------------------------------------------------------

    cross_edges = (
        edge_modules[
            ~edge_modules[
                "within_module"
            ]
        ]
        .copy()
    )

    cross_summary = (
        cross_edges
        .groupby(
            [
                "source_community",
                "target_community",
            ]
        )
        .agg(
            cross_associations=(
                "source",
                "size",
            ),

            cross_evidence=(
                "n_evidence",
                "sum",
            ),
        )
        .reset_index()
    )

    return (
        node_info,
        chemical_composition,
        disease_composition,
        edge_modules,
        internal_summary,
        cross_summary,
    )


# ============================================================
# 12. Apply module-specific 5% chemical-category rule
# ============================================================

def prepare_chemical_composition(
    chemical_composition,
):

    df = (
        chemical_composition[
            [
                "community",
                "category",
                "n_chemicals",
            ]
        ]
        .copy()
    )

    # Total chemicals in each module
    df[
        "module_total_chemicals"
    ] = (
        df
        .groupby(
            "community"
        )[
            "n_chemicals"
        ]
        .transform("sum")
    )

    # Original module-specific percentages
    df[
        "fraction_original"
    ] = (
        df[
            "n_chemicals"
        ]
        /
        df[
            "module_total_chemicals"
        ]
    )

    df[
        "percentage_original"
    ] = (
        100
        *
        df[
            "fraction_original"
        ]
    )

    # Module-specific 5% criterion
    df[
        "keep_in_this_module"
    ] = (
        df[
            "percentage_original"
        ]
        >=
        MIN_MODULE_PERCENTAGE
    )

    df["decision"] = np.where(
        df[
            "keep_in_this_module"
        ],
        "Keep: >=5% in this module",
        "Others: <5% in this module",
    )

    df[
        "category_final"
    ] = np.where(
        df[
            "keep_in_this_module"
        ],
        df[
            "category"
        ],
        "Others",
    )

    decision_table = (
        df[
            [
                "community",
                "category",
                "n_chemicals",
                "module_total_chemicals",
                "fraction_original",
                "percentage_original",
                "keep_in_this_module",
                "decision",
                "category_final",
            ]
        ]
        .copy()
    )

    # --------------------------------------------------------
    # Aggregate <5% categories into Others
    # --------------------------------------------------------

    final_long = (
        df
        .groupby(
            [
                "community",
                "category_final",
            ],
            as_index=False,
        )
        .agg(
            n_chemicals=(
                "n_chemicals",
                "sum",
            )
        )
    )

    final_long[
        "module_total_chemicals"
    ] = (
        final_long
        .groupby(
            "community"
        )[
            "n_chemicals"
        ]
        .transform("sum")
    )

    final_long[
        "fraction"
    ] = (
        final_long[
            "n_chemicals"
        ]
        /
        final_long[
            "module_total_chemicals"
        ]
    )

    final_long[
        "percentage"
    ] = (
        100
        *
        final_long[
            "fraction"
        ]
    )

    # Dynamic module order
    module_order = sorted(
        final_long[
            "community"
        ]
        .unique(),
        key=module_sort_key,
    )

    # --------------------------------------------------------
    # Global plotting order
    #
    # Category inclusion is determined within each module,
    # whereas plotting order is determined across all modules.
    # --------------------------------------------------------

    category_order = (
        final_long[
            final_long[
                "category_final"
            ]
            != "Others"
        ]
        .groupby(
            "category_final"
        )[
            "n_chemicals"
        ]
        .sum()
        .sort_values(
            ascending=False
        )
        .index
        .tolist()
    )

    if (
        "Others"
        in final_long[
            "category_final"
        ].unique()
    ):
        category_order.append(
            "Others"
        )

    # --------------------------------------------------------
    # Wide plotting table
    # --------------------------------------------------------

    wide = (
        final_long
        .pivot(
            index="community",
            columns="category_final",
            values="percentage",
        )
        .fillna(0)
        .reindex(
            module_order
        )
    )

    for category in category_order:

        if category not in wide.columns:
            wide[category] = 0

    wide = wide[
        category_order
    ]

    # --------------------------------------------------------
    # QC 1: percentages must sum to 100%
    # --------------------------------------------------------

    percentage_check = (
        wide.sum(
            axis=1
        )
    )

    if not np.allclose(
        percentage_check.values,
        100,
        atol=1e-6,
    ):
        raise ValueError(
            "Module percentages do not sum to 100%."
        )

    # --------------------------------------------------------
    # QC 2: chemical counts must remain unchanged
    # --------------------------------------------------------

    original_counts = (
        df
        .groupby(
            "community"
        )[
            "n_chemicals"
        ]
        .sum()
        .reindex(
            module_order
        )
    )

    final_counts = (
        final_long
        .groupby(
            "community"
        )[
            "n_chemicals"
        ]
        .sum()
        .reindex(
            module_order
        )
    )

    count_check = pd.DataFrame(
        {
            "original_n_chemicals":
                original_counts,

            "final_n_chemicals":
                final_counts,
        }
    )

    count_check[
        "difference"
    ] = (
        count_check[
            "final_n_chemicals"
        ]
        -
        count_check[
            "original_n_chemicals"
        ]
    )

    if not np.allclose(
        count_check[
            "difference"
        ]
        .fillna(0)
        .values,
        0,
    ):
        raise ValueError(
            "Chemical counts changed after "
            "category aggregation."
        )

    return (
        decision_table,
        final_long,
        wide,
        count_check,
    )


# ============================================================
# 13. Save analysis outputs
# ============================================================

def save_outputs(
    membership_df,
    community_summary,
    node_info,
    chemical_composition,
    disease_composition,
    edge_modules,
    internal_summary,
    cross_summary,
    decision_table,
    final_long,
    wide,
    count_check,
):

    membership_df.to_csv(
        RESULT_DIR
        / "Figure3_Leiden_node_communities.tsv",
        sep="\t",
        index=False,
    )

    community_summary.to_csv(
        RESULT_DIR
        / "Figure3_Leiden_community_summary.tsv",
        sep="\t",
        index=False,
    )

    node_info.to_csv(
        RESULT_DIR
        / "Figure3_nodes_with_annotation.tsv",
        sep="\t",
        index=False,
    )

    chemical_composition.to_csv(
        RESULT_DIR
        / "Figure3_module_chemical_composition.tsv",
        sep="\t",
        index=False,
    )

    disease_composition.to_csv(
        RESULT_DIR
        / "Figure3_module_disease_composition.tsv",
        sep="\t",
        index=False,
    )

    edge_modules.to_csv(
        RESULT_DIR
        / "Figure3_edges_with_communities.tsv",
        sep="\t",
        index=False,
    )

    internal_summary.to_csv(
        RESULT_DIR
        / "Figure3_module_internal_evidence.tsv",
        sep="\t",
        index=False,
    )

    cross_summary.to_csv(
        RESULT_DIR
        / "Figure3_module_cross_edges.tsv",
        sep="\t",
        index=False,
    )

    decision_table.to_csv(
        RESULT_DIR
        / "Figure3_chemical_category_decisions.tsv",
        sep="\t",
        index=False,
    )

    final_long.to_csv(
        RESULT_DIR
        / "Figure3_chemical_composition_grouped.tsv",
        sep="\t",
        index=False,
    )

    # --------------------------------------------------------
    # Combined workbook for plotting and manual inspection
    # --------------------------------------------------------

    workbook = (
        RESULT_DIR
        / "Figure3_chemical_composition.xlsx"
    )

    with pd.ExcelWriter(
        workbook,
        engine="openpyxl",
    ) as writer:

        wide.round(
            4
        ).to_excel(
            writer,
            sheet_name="Composition wide",
        )

        final_long.to_excel(
            writer,
            sheet_name="Composition long",
            index=False,
        )

        decision_table.to_excel(
            writer,
            sheet_name="Module decisions",
            index=False,
        )

        count_check.to_excel(
            writer,
            sheet_name="Count QC",
        )


# ============================================================
# 14. Main analysis
# ============================================================

def main():

    # --------------------------------------------------------
    # Input
    # --------------------------------------------------------

    edges, node_annotations = (
        read_input_data()
    )

    # --------------------------------------------------------
    # Network
    # --------------------------------------------------------

    (
        graph,
        node_names,
        chemicals,
        diseases,
    ) = build_network(
        edges
    )

    # --------------------------------------------------------
    # Resolution analyses
    # --------------------------------------------------------

    broad_resolution_scan(
        graph
    )

    resolution_stability_analysis(
        graph
    )

    # --------------------------------------------------------
    # Representative final partition
    # --------------------------------------------------------

    (
        best_membership,
        best_seed,
        best_mean_ari,
    ) = select_representative_partition(
        graph
    )

    # --------------------------------------------------------
    # Module membership
    # --------------------------------------------------------

    (
        membership_df,
        community_summary,
    ) = create_membership_table(
        node_names=node_names,
        chemicals=chemicals,
        best_membership=best_membership,
    )

    # --------------------------------------------------------
    # Module annotation and evidence structure
    # --------------------------------------------------------

    (
        node_info,
        chemical_composition,
        disease_composition,
        edge_modules,
        internal_summary,
        cross_summary,
    ) = characterize_modules(
        membership_df=membership_df,
        node_annotations=node_annotations,
        edges=edges,
    )

    # --------------------------------------------------------
    # Figure 3 chemical-composition plotting data
    # --------------------------------------------------------

    (
        decision_table,
        final_long,
        wide,
        count_check,
    ) = prepare_chemical_composition(
        chemical_composition
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    save_outputs(
        membership_df=membership_df,
        community_summary=community_summary,
        node_info=node_info,
        chemical_composition=chemical_composition,
        disease_composition=disease_composition,
        edge_modules=edge_modules,
        internal_summary=internal_summary,
        cross_summary=cross_summary,
        decision_table=decision_table,
        final_long=final_long,
        wide=wide,
        count_check=count_check,
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("FIGURE 3 LEIDEN ANALYSIS COMPLETED")
    print("=" * 70)

    print(
        f"""
Input network
-------------
Nodes                 : {graph.vcount()}
Chemicals             : {len(chemicals)}
Diseases              : {len(diseases)}
Associations          : {graph.ecount()}

Final Leiden analysis
---------------------
Resolution            : {FINAL_RESOLUTION}
Independent runs      : {FINAL_RUNS}
Representative seed   : {best_seed}
Mean ARI              : {best_mean_ari:.4f}
Number of modules     : {len(community_summary)}

Module sizes
------------
{community_summary.to_string(index=False)}

Output directory
----------------
{RESULT_DIR}
"""
    )


# ============================================================
# 15. Run
# ============================================================

if __name__ == "__main__":
    main()