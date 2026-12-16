###############################################################
# Figure 4 - Global Moran's I and Local Moran's I (LISA)
# Research–burden mismatch spatial autocorrelation analysis
#
# Input:
# ../data/research_burden_mismatch_index_map.csv
#
# Main variable:
# Mismatch_score
#
# Outputs:
# 1. mismatch_moran_input.gpkg
# 2. mismatch_LISA_results.csv
# 3. Moran_global_results.csv
# 4. LISA_cluster_map.png
# 5. Moran_scatter_plot.png
###############################################################


# ============================================================
# 0. Import packages
# ============================================================

import os
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt

from shapely import wkt
from matplotlib.patches import Patch

from libpysal.weights import Queen
from esda.moran import Moran, Moran_Local


# ============================================================
# 1. File paths
# ============================================================

map_path = r"../data/research_burden_mismatch_index_map.csv"
result_dir = r"../results/Figure4"

os.makedirs(
    result_dir,
    exist_ok=True
)


# ============================================================
# 2. Read map data
# ============================================================

print("\n" + "=" * 70)
print("READING MAP DATA")
print("=" * 70)


# ------------------------------------------------------------
# CSV with WKT geometry
# ------------------------------------------------------------

if map_path.lower().endswith(".csv"):

    map_df = pd.read_csv(
        map_path
    )

    print(
        "Input detected as CSV."
    )

    # Check geometry column
    if "geometry" not in map_df.columns:
        raise ValueError(
            "The input CSV does not contain a 'geometry' column."
        )

    # Convert WKT to Shapely geometry
    map_df["geometry"] = (
        map_df["geometry"]
        .apply(
            lambda x:
            wkt.loads(x)
            if pd.notna(x)
            else None
        )
    )

    # Convert to GeoDataFrame
    map_df = gpd.GeoDataFrame(
        map_df,
        geometry="geometry",
        crs="EPSG:4326"
    )


# ------------------------------------------------------------
# Other GIS formats
# ------------------------------------------------------------

else:

    map_df = gpd.read_file(
        map_path
    )


print("\nFirst five rows:")
print(
    map_df.head()
)

print("\nColumns:")
print(
    map_df.columns.tolist()
)

print(
    "\nGeometry column:",
    map_df.geometry.name
)

print(
    "CRS:",
    map_df.crs
)

print(
    "Number of spatial units:",
    len(map_df)
)


# ============================================================
# 3. Remove Antarctica
# ============================================================

print("\n" + "=" * 70)
print("DATA CLEANING")
print("=" * 70)


if "ADMIN" not in map_df.columns:
    raise ValueError(
        "Column 'ADMIN' was not found in the input data."
    )


map_df = map_df[
    map_df["ADMIN"] != "Antarctica"
].copy()


print(
    "Number of spatial units after removing Antarctica:",
    len(map_df)
)


# ============================================================
# 4. Prepare mismatch variable
# ============================================================

value_col = "Mismatch_score"


if value_col not in map_df.columns:
    raise ValueError(
        f"Column '{value_col}' was not found in the input data."
    )


# Convert to numeric
map_df[value_col] = pd.to_numeric(
    map_df[value_col],
    errors="coerce"
)


print("\nMismatch score summary before removing missing data:")

print(
    map_df[value_col].describe()
)


missing_n = (
    map_df[value_col]
    .isna()
    .sum()
)


print(
    "\nMissing mismatch values:",
    missing_n
)


# ============================================================
# IMPORTANT:
# Missing values are NOT converted to zero.
# A missing value is not equivalent to zero mismatch.
# ============================================================

map_df = map_df[
    map_df[value_col].notna()
].copy()


# Remove missing geometry
map_df = map_df[
    map_df.geometry.notna()
].copy()


# Remove empty geometry
map_df = map_df[
    ~map_df.geometry.is_empty
].copy()


# Reset index
map_df = map_df.reset_index(
    drop=True
)


print(
    "Number of spatial units used in Moran analysis:",
    len(map_df)
)


print("\nFinal mismatch summary:")

print(
    map_df[value_col].describe()
)


# ============================================================
# 5. Check geometry validity
# ============================================================

invalid_geometry = (
    ~map_df.geometry.is_valid
)


n_invalid = int(
    invalid_geometry.sum()
)


print(
    "\nInvalid geometries:",
    n_invalid
)


# Try repairing invalid polygons if necessary
if n_invalid > 0:

    print(
        "Repairing invalid geometries using buffer(0)..."
    )

    map_df.loc[
        invalid_geometry,
        "geometry"
    ] = (
        map_df.loc[
            invalid_geometry,
            "geometry"
        ]
        .buffer(0)
    )


print(
    "Invalid geometries after repair:",
    int(
        (~map_df.geometry.is_valid).sum()
    )
)


# ============================================================
# 6. Build Queen contiguity spatial weights
# ============================================================

print("\n" + "=" * 70)
print("BUILDING SPATIAL WEIGHTS")
print("=" * 70)


w = Queen.from_dataframe(
    map_df,
    use_index=True
)


# Row-standardized spatial weights
w.transform = "r"


print(
    "Number of spatial observations:",
    w.n
)


print(
    "Number of disconnected components:",
    w.n_components
)


print(
    "Number of islands:",
    len(w.islands)
)


if len(w.islands) > 0:

    island_names = (
        map_df.loc[
            w.islands,
            "ADMIN"
        ]
        .tolist()
    )

    print(
        "\nCountries/regions with no Queen neighbors:"
    )

    print(
        island_names
    )


# ============================================================
# 7. Global Moran's I
# ============================================================

print("\n" + "=" * 70)
print("GLOBAL MORAN'S I")
print("=" * 70)


y = (
    map_df[value_col]
    .astype(float)
    .values
)


# Reproducibility
np.random.seed(
    12345
)


# 9999 random permutations
moran = Moran(
    y,
    w,
    permutations=9999
)


print(
    f"Moran's I       = {moran.I:.6f}"
)

print(
    f"Expected I      = {moran.EI:.6f}"
)

print(
    f"Permutation P   = {moran.p_sim:.6f}"
)

print(
    f"Z simulation    = {moran.z_sim:.4f}"
)


# ============================================================
# 8. Save Global Moran results
# ============================================================

global_moran_results = pd.DataFrame(
    {
        "Variable": [
            value_col
        ],

        "N": [
            len(map_df)
        ],

        "Moran_I": [
            moran.I
        ],

        "Expected_I": [
            moran.EI
        ],

        "Z_sim": [
            moran.z_sim
        ],

        "P_sim": [
            moran.p_sim
        ],

        "Permutations": [
            9999
        ],

        "Spatial_weights": [
            "Queen contiguity, row-standardized"
        ]
    }
)


global_output = os.path.join(
    result_dir,
    "Moran_global_results.csv"
)


global_moran_results.to_csv(
    global_output,
    index=False
)


print(
    "\nSaved:",
    global_output
)


# ============================================================
# 9. Local Moran's I (LISA)
# ============================================================

print("\n" + "=" * 70)
print("LOCAL MORAN'S I / LISA")
print("=" * 70)


np.random.seed(
    12345
)


# Moran_Local versions differ slightly in seed support.
# This form works with recent esda versions.
try:

    lisa = Moran_Local(
        y,
        w,
        permutations=9999,
        seed=12345
    )

except TypeError:

    # Compatibility with older esda versions
    lisa = Moran_Local(
        y,
        w,
        permutations=9999
    )


# ------------------------------------------------------------
# Save Local Moran statistics
# ------------------------------------------------------------

map_df["LISA_I"] = (
    lisa.Is
)


map_df["LISA_p"] = (
    lisa.p_sim
)


# ============================================================
# Quadrant coding used by esda:
#
# 1 = High-High
# 2 = Low-High
# 3 = Low-Low
# 4 = High-Low
# ============================================================

map_df["LISA_cluster"] = (
    lisa.q
)


# ============================================================
# 10. Apply significance threshold
# ============================================================

significance_level = 0.05


map_df.loc[
    map_df["LISA_p"] > significance_level,
    "LISA_cluster"
] = 0


# ============================================================
# 11. Convert cluster codes to labels
# ============================================================

lisa_label_dict = {

    0: "Not significant",

    1: "High-High",

    2: "Low-High",

    3: "Low-Low",

    4: "High-Low"
}


map_df["LISA_label"] = (
    map_df["LISA_cluster"]
    .map(
        lisa_label_dict
    )
)


# ============================================================
# 12. Check LISA results
# ============================================================

print(
    "\nFirst 20 LISA results:"
)


print(
    map_df[
        [
            "ADMIN",
            value_col,
            "LISA_I",
            "LISA_p",
            "LISA_cluster",
            "LISA_label"
        ]
    ]
    .head(20)
    .to_string(
        index=False
    )
)


print(
    "\nLISA cluster counts:"
)


print(
    map_df[
        "LISA_label"
    ]
    .value_counts()
)


print(
    "\nSignificant LISA clusters only:"
)


print(
    map_df[
        map_df["LISA_cluster"] != 0
    ][
        [
            "ADMIN",
            value_col,
            "LISA_I",
            "LISA_p",
            "LISA_label"
        ]
    ]
    .sort_values(
        [
            "LISA_label",
            "LISA_p"
        ]
    )
    .to_string(
        index=False
    )
)


# ============================================================
# 13. Save complete spatial results
# ============================================================

gpkg_output = os.path.join(
    result_dir,
    "mismatch_moran_input.gpkg"
)


map_df.to_file(
    gpkg_output,
    driver="GPKG"
)


print(
    "\nSaved:",
    gpkg_output
)


# ============================================================
# 14. Save table-format LISA results
# ============================================================

lisa_output = os.path.join(
    result_dir,
    "mismatch_LISA_results.csv"
)


columns_to_save = [
    "ADMIN",
    value_col,
    "LISA_I",
    "LISA_p",
    "LISA_cluster",
    "LISA_label"
]


# Add ISO code if present
for possible_iso in [
    "ISO_A3",
    "iso3",
    "ISO3"
]:

    if possible_iso in map_df.columns:

        columns_to_save.insert(
            1,
            possible_iso
        )

        break


map_df[
    columns_to_save
].to_csv(
    lisa_output,
    index=False
)


print(
    "Saved:",
    lisa_output
)


# ============================================================
# 15. LISA cluster map
# ============================================================

print("\n" + "=" * 70)
print("DRAWING LISA CLUSTER MAP")
print("=" * 70)


colors = {

    "Not significant":
        "#D9D9D9",

    "High-High":
        "#B2182B",

    "Low-High":
        "#67A9CF",

    "Low-Low":
        "#2166AC",

    "High-Low":
        "#EF8A62"
}


fig, ax = plt.subplots(
    figsize=(12, 6),
    dpi=300
)


# ------------------------------------------------------------
# Plot each cluster separately
# ------------------------------------------------------------

for label, color in colors.items():

    subset = map_df[
        map_df["LISA_label"] == label
    ]

    if len(subset) > 0:

        subset.plot(
            ax=ax,
            color=color,
            edgecolor="white",
            linewidth=0.25
        )


# ------------------------------------------------------------
# Legend
# ------------------------------------------------------------

legend_elements = [

    Patch(
        facecolor=color,
        edgecolor="none",
        label=label
    )

    for label, color
    in colors.items()
]


ax.legend(
    handles=legend_elements,
    title="LISA cluster",
    loc="lower left",
    frameon=False,
    fontsize=9,
    title_fontsize=10
)


# ------------------------------------------------------------
# Appearance
# ------------------------------------------------------------

ax.set_axis_off()


ax.set_title(
    "Local spatial clustering of research–burden mismatch",
    fontsize=14,
    pad=10
)


plt.tight_layout()


lisa_map_output = os.path.join(
    result_dir,
    "LISA_cluster_map.png"
)


plt.savefig(
    lisa_map_output,
    dpi=600,
    bbox_inches="tight"
)


plt.show()


print(
    "Saved:",
    lisa_map_output
)


# ============================================================
# 16. Moran scatter plot
# ============================================================

print("\n" + "=" * 70)
print("DRAWING MORAN SCATTER PLOT")
print("=" * 70)


# ------------------------------------------------------------
# Standardize mismatch score
# ------------------------------------------------------------

x = (
    map_df[value_col]
    .astype(float)
    .values
)


z = (
    x - np.mean(x)
) / np.std(
    x,
    ddof=0
)


# ------------------------------------------------------------
# Spatial lag of standardized mismatch
# ------------------------------------------------------------

wz = (
    w.sparse
    .dot(z)
)


# ------------------------------------------------------------
# Regression line
# ------------------------------------------------------------

coef = np.polyfit(
    z,
    wz,
    1
)


x_line = np.linspace(
    z.min(),
    z.max(),
    200
)


y_line = (
    coef[0] * x_line
    + coef[1]
)


# ============================================================
# 17. Plot Moran scatter plot
# ============================================================

fig, ax = plt.subplots(
    figsize=(5.5, 5.5),
    dpi=300
)


# ------------------------------------------------------------
# Scatter points
# ------------------------------------------------------------

ax.scatter(
    z,
    wz,
    s=28,
    alpha=0.70,
    edgecolors="none"
)


# ------------------------------------------------------------
# Regression line
# ------------------------------------------------------------

ax.plot(
    x_line,
    y_line,
    linewidth=1.5
)


# ------------------------------------------------------------
# Zero reference lines
# ------------------------------------------------------------

ax.axhline(
    0,
    linewidth=0.8,
    linestyle="--"
)


ax.axvline(
    0,
    linewidth=0.8,
    linestyle="--"
)


# ============================================================
# 18. Quadrant labels
# ============================================================

x_min = z.min()
x_max = z.max()

y_min = wz.min()
y_max = wz.max()


x_range = (
    x_max - x_min
)

y_range = (
    y_max - y_min
)


# HH
ax.text(
    x_max - 0.08 * x_range,
    y_max - 0.08 * y_range,
    "HH",
    ha="center",
    va="center",
    fontsize=12
)


# LH
ax.text(
    x_min + 0.08 * x_range,
    y_max - 0.08 * y_range,
    "LH",
    ha="center",
    va="center",
    fontsize=12
)


# LL
ax.text(
    x_min + 0.08 * x_range,
    y_min + 0.08 * y_range,
    "LL",
    ha="center",
    va="center",
    fontsize=12
)


# HL
ax.text(
    x_max - 0.08 * x_range,
    y_min + 0.08 * y_range,
    "HL",
    ha="center",
    va="center",
    fontsize=12
)


# ============================================================
# 19. Axis labels
# ============================================================

ax.set_xlabel(
    "Standardized research–burden mismatch",
    fontsize=11
)


ax.set_ylabel(
    "Spatial lag of standardized mismatch",
    fontsize=11
)


# ============================================================
# 20. Automatically format Moran P-value
# ============================================================

if moran.p_sim < 0.001:

    p_text = "P < 0.001"

else:

    p_text = (
        f"P = {moran.p_sim:.3f}"
    )


ax.set_title(
    "Moran scatter plot\n"
    f"I = {moran.I:.3f}, {p_text}",
    fontsize=12
)


# ------------------------------------------------------------
# Clean figure style
# ------------------------------------------------------------

ax.spines[
    "top"
].set_visible(
    False
)


ax.spines[
    "right"
].set_visible(
    False
)


ax.tick_params(
    labelsize=9
)


plt.tight_layout()


moran_fig_output = os.path.join(
    result_dir,
    "Moran_scatter_plot.png"
)


plt.savefig(
    moran_fig_output,
    dpi=600,
    bbox_inches="tight"
)


plt.show()


print(
    "Saved:",
    moran_fig_output
)


# ============================================================
# 21. Final summary
# ============================================================

print("\n" + "=" * 70)

print(
    "ANALYSIS COMPLETED"
)

print("=" * 70)


print(
    f"""
Global Moran's I
----------------
N            = {len(map_df)}
Moran's I    = {moran.I:.6f}
Expected I   = {moran.EI:.6f}
Z simulation = {moran.z_sim:.4f}
P simulation = {moran.p_sim:.6f}
Permutations = 9999


LISA clusters
-------------
{map_df["LISA_label"].value_counts().to_string()}


Output files
------------
{global_output}
{lisa_output}
{gpkg_output}
{lisa_map_output}
{moran_fig_output}
"""
)