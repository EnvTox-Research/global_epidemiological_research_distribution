###############################################################
# Figure 5b
# Research capacity × public-health need × current research gap
#
# Bayesian negative binomial model and country-level indices
###############################################################


# ============================================================
# 1. Import packages
# ============================================================

import os
import numpy as np
import pandas as pd
import pymc as pm
import arviz as az


# ============================================================
# 2. File paths
# ============================================================

input_file = r"../data/bayesian.csv"
output_dir = r"../results/Figure5"

os.makedirs(
    output_dir,
    exist_ok=True
)


# ============================================================
# 3. Import data
# ============================================================

df = pd.read_csv(
    input_file
)

print("Data shape:", df.shape)


# ============================================================
# 4. Construct the dependent variable
# ============================================================
# Number of environmental epidemiological studies
# conducted in each country

df["studies"] = (
    pd.to_numeric(
        df["n_unique_studies"],
        errors="coerce"
    )
    .fillna(0)
    .astype(int)
)

print("\nOutcome summary")
print("------------------------------")
print("Countries =", len(df))
print("Total studies =", df["studies"].sum())
print(
    "Zero-study countries =",
    (df["studies"] == 0).sum()
)
print(
    "Zero proportion =",
    round(
        (df["studies"] == 0).mean(),
        3
    )
)


# ============================================================
# 5. Construct research capacity
# ============================================================
# Scientific articles per capita on the log scale:
#
# ln(articles per capita)
# = ln(articles) - ln(population)

df["ln_articles_per_capita"] = (
    df["Ln(Scientific and technical journal articles)"]
    -
    df["Ln(population)"]
)


# Standardize to mean = 0 and SD = 1

df["z_articles_per_capita"] = (
    df["ln_articles_per_capita"]
    -
    df["ln_articles_per_capita"].mean()
) / df["ln_articles_per_capita"].std(
    ddof=1
)


# ============================================================
# 6. Define Figure 5b model variables
# ============================================================
# Reduced model based on the Figure 5a analysis.
#
# Population density and industrial variables are not included
# in the construction of the Figure 5b indices.

predictors_5b = {

    # Public-health / environmental need
    "GBD burden":
        "z_ln(GBD)",

    "PM2.5":
        "z_PM25_2023",

    # Structural capacity
    "Population":
        "z_Ln(population)",

    "GDP":
        "z_Ln(GDP)",

    "Research capacity":
        "z_articles_per_capita"
}


factor_names = list(
    predictors_5b.keys()
)

variable_names = list(
    predictors_5b.values()
)


# ============================================================
# 7. Prepare complete-case model dataset
# ============================================================

model_cols = (
    [
        "iso3",
        "country",
        "studies"
    ]
    +
    variable_names
)


model_df = (
    df[model_cols]
    .dropna()
    .copy()
    .reset_index(drop=True)
)


print("\nModel dataset")
print("------------------------------")
print(
    "Countries included =",
    len(model_df)
)
print(
    "Countries with studies =",
    (model_df["studies"] > 0).sum()
)
print(
    "Countries without studies =",
    (model_df["studies"] == 0).sum()
)
print(
    "Total studies represented =",
    model_df["studies"].sum()
)


# ============================================================
# 8. Prepare model matrices
# ============================================================

X = (
    model_df[variable_names]
    .astype(float)
    .to_numpy()
)

y = (
    model_df["studies"]
    .to_numpy()
)


print("\nModel dimensions")
print("------------------------------")
print("X shape:", X.shape)
print("y shape:", y.shape)

print("\nPredictors:")
for factor in factor_names:
    print(" -", factor)


# ============================================================
# 9. Bayesian negative binomial regression
# ============================================================
#
# y_i ~ NegativeBinomial(mu_i, alpha)
#
# log(mu_i) =
#     intercept
#     + beta_1 X_1
#     + beta_2 X_2
#     + ...
#
# All predictors are standardized.
# ============================================================

coords = {

    "country":
        model_df["iso3"].values,

    "predictor":
        factor_names
}


with pm.Model(
    coords=coords
) as model_5b:

    # Predictor matrix
    X_data = pm.Data(
        "X",
        X,
        dims=(
            "country",
            "predictor"
        )
    )

    # Intercept
    intercept = pm.Normal(
        "intercept",
        mu=np.log(
            y.mean() + 0.1
        ),
        sigma=2
    )

    # Regression coefficients
    beta = pm.Normal(
        "beta",
        mu=0,
        sigma=1,
        dims="predictor"
    )

    # Negative-binomial dispersion
    alpha = pm.Exponential(
        "alpha",
        lam=1
    )

    # Linear predictor
    eta = pm.Deterministic(
        "eta",
        intercept
        +
        pm.math.dot(
            X_data,
            beta
        ),
        dims="country"
    )

    # Expected study count
    mu = pm.Deterministic(
        "mu",
        pm.math.exp(
            eta
        ),
        dims="country"
    )

    # Observed study counts
    y_obs = pm.NegativeBinomial(
        "y_obs",
        mu=mu,
        alpha=alpha,
        observed=y,
        dims="country"
    )

    # --------------------------------------------------------
    # MCMC sampling
    #
    # cores=1 avoids Windows multiprocessing errors while
    # retaining four independent MCMC chains.
    # --------------------------------------------------------

    trace_5b = pm.sample(
        draws=2000,
        tune=2000,
        chains=4,
        cores=1,
        target_accept=0.95,
        random_seed=42,
        return_inferencedata=True
    )


# ============================================================
# 10. Posterior diagnostics
# ============================================================

summary_5b = az.summary(
    trace_5b,
    var_names=[
        "intercept",
        "beta",
        "alpha"
    ],
    ci_prob=0.95,
    ci_kind="hdi"
)


print("\nPosterior summary")
print("------------------------------")
print(summary_5b)


# Number of divergent transitions

divergences = (
    trace_5b
    .sample_stats["diverging"]
    .sum()
    .item()
)

print(
    "\nDivergences =",
    divergences
)


# ============================================================
# 11. Extract posterior coefficients
# ============================================================

beta_post = (
    trace_5b
    .posterior["beta"]
    .stack(
        sample=(
            "chain",
            "draw"
        )
    )
    .transpose(
        "predictor",
        "sample"
    )
)


beta_results = []


for factor in factor_names:

    samples = (
        beta_post
        .sel(
            predictor=factor
        )
        .values
    )

    beta_mean = (
        samples.mean()
    )

    # 95% equal-tail credible interval
    lower = np.quantile(
        samples,
        0.025
    )

    upper = np.quantile(
        samples,
        0.975
    )

    p_positive = np.mean(
        samples > 0
    )

    p_negative = np.mean(
        samples < 0
    )

    # Incidence-rate ratio
    irr = np.exp(
        beta_mean
    )

    irr_lower = np.exp(
        lower
    )

    irr_upper = np.exp(
        upper
    )


    beta_results.append({

        "Factor":
            factor,

        "Beta":
            beta_mean,

        "CrI_lower":
            lower,

        "CrI_upper":
            upper,

        "P_beta_positive":
            p_positive,

        "P_beta_negative":
            p_negative,

        "IRR":
            irr,

        "IRR_lower":
            irr_lower,

        "IRR_upper":
            irr_upper
    })


beta_5b_df = pd.DataFrame(
    beta_results
)


print("\nBayesian coefficient estimates")
print("------------------------------")

print(
    beta_5b_df
    .round(3)
    .to_string(
        index=False
    )
)


# ============================================================
# 12. Extract coefficients used for structural capacity
# ============================================================

beta_population = (
    beta_post
    .sel(
        predictor="Population"
    )
    .mean()
    .item()
)


beta_gdp = (
    beta_post
    .sel(
        predictor="GDP"
    )
    .mean()
    .item()
)


beta_research = (
    beta_post
    .sel(
        predictor="Research capacity"
    )
    .mean()
    .item()
)


print("\nStructural-capacity coefficients")
print("------------------------------")

print(
    "Population beta =",
    round(
        beta_population,
        3
    )
)

print(
    "GDP beta =",
    round(
        beta_gdp,
        3
    )
)

print(
    "Research capacity beta =",
    round(
        beta_research,
        3
    )
)


# ============================================================
# 13. Structural research capacity
# ============================================================
#
# Weighted combination of:
#   Population
#   GDP
#   Scientific articles per capita
#
# Weights are posterior mean regression coefficients.
# ============================================================

model_df["capacity_raw"] = (

    beta_population
    *
    model_df[
        "z_Ln(population)"
    ]

    +

    beta_gdp
    *
    model_df[
        "z_Ln(GDP)"
    ]

    +

    beta_research
    *
    model_df[
        "z_articles_per_capita"
    ]
)


# ============================================================
# 14. Capacity percentile score
# ============================================================
#
# Example:
# capacity_score = 0.90
# means the country's structural research capacity is higher
# than approximately 90% of countries in the analysis.
# ============================================================

model_df["capacity_score"] = (
    model_df["capacity_raw"]
    .rank(
        method="average",
        pct=True
    )
)


# ============================================================
# 15. Public-health / environmental research need
# ============================================================

# GBD burden percentile

model_df["gbd_need"] = (
    model_df["z_ln(GBD)"]
    .rank(
        method="average",
        pct=True
    )
)


# PM2.5 percentile

model_df["pm25_need"] = (
    model_df["z_PM25_2023"]
    .rank(
        method="average",
        pct=True
    )
)


# Equal-weight composite need score

model_df["need_score"] = (

    model_df["gbd_need"]
    +
    model_df["pm25_need"]

) / 2


# ============================================================
# 16. Current research attention
# ============================================================
#
# Log transformation reduces the influence of countries with
# exceptionally large numbers of studies.
# ============================================================

log_studies = np.log1p(
    model_df["studies"]
)


model_df["research_attention"] = (
    log_studies
    /
    log_studies.max()
)


# ============================================================
# 17. Current research gap
# ============================================================
#
# Higher value = lower current research attention
# ============================================================

model_df["research_gap"] = (
    1
    -
    model_df["research_attention"]
)


# ============================================================
# 18. Construct Figure 5b dataset
# ============================================================

figure5b_df = model_df[
    [
        "iso3",
        "country",
        "studies",

        "capacity_raw",
        "capacity_score",

        "gbd_need",
        "pm25_need",
        "need_score",

        "research_attention",
        "research_gap"
    ]
].copy()


# ============================================================
# 19. Define exploratory high-priority categories
# ============================================================

# Top quartile of structural capacity

figure5b_df["high_capacity"] = (
    figure5b_df["capacity_score"]
    >= 0.75
)


# Top quartile of public-health need

figure5b_df["high_need"] = (
    figure5b_df["need_score"]
    >= 0.75
)


# Top quartile of current research gap

gap_threshold = (
    figure5b_df["research_gap"]
    .quantile(
        0.75
    )
)


figure5b_df["high_gap"] = (
    figure5b_df["research_gap"]
    >= gap_threshold
)


print(
    "\n75th percentile gap threshold =",
    round(
        gap_threshold,
        3
    )
)


# ============================================================
# 20. Capacity opportunity countries
# ============================================================
# High capacity + high gap

capacity_opportunity = (
    figure5b_df[
        figure5b_df["high_capacity"]
        &
        figure5b_df["high_gap"]
    ]
    .sort_values(
        [
            "capacity_score",
            "research_gap"
        ],
        ascending=[
            False,
            False
        ]
    )
)


print("\nHigh capacity + high gap")
print("------------------------------")

print(
    capacity_opportunity[
        [
            "country",
            "studies",
            "capacity_score",
            "need_score",
            "research_gap"
        ]
    ]
    .round(3)
    .to_string(
        index=False
    )
)


# ============================================================
# 21. Need-priority countries
# ============================================================
# High need + high gap

need_priority = (
    figure5b_df[
        figure5b_df["high_need"]
        &
        figure5b_df["high_gap"]
    ]
    .sort_values(
        [
            "need_score",
            "research_gap"
        ],
        ascending=[
            False,
            False
        ]
    )
)


print("\nHigh need + high gap")
print("------------------------------")

print(
    need_priority[
        [
            "country",
            "studies",
            "capacity_score",
            "need_score",
            "research_gap"
        ]
    ]
    .round(3)
    .to_string(
        index=False
    )
)


# ============================================================
# 22. Strategic-priority countries
# ============================================================
# High capacity + high need + high gap

strategic_priority = (
    figure5b_df[
        figure5b_df["high_capacity"]
        &
        figure5b_df["high_need"]
        &
        figure5b_df["high_gap"]
    ]
    .sort_values(
        [
            "need_score",
            "capacity_score",
            "research_gap"
        ],
        ascending=[
            False,
            False,
            False
        ]
    )
)


print("\nHigh capacity + high need + high gap")
print("------------------------------")

print(
    strategic_priority[
        [
            "country",
            "studies",
            "capacity_score",
            "need_score",
            "research_gap"
        ]
    ]
    .round(3)
    .to_string(
        index=False
    )
)


# ============================================================
# 23. Save Figure 5b outputs
# ============================================================

figure5b_df.to_csv(
    os.path.join(
        output_dir,
        "Figure5b_country_capacity_need_gap.csv"
    ),
    index=False
)


figure5b_df.to_excel(
    os.path.join(
        output_dir,
        "Figure5b_country_capacity_need_gap.xlsx"
    ),
    index=False
)


beta_5b_df.to_csv(
    os.path.join(
        output_dir,
        "Figure5b_Bayesian_coefficients.csv"
    ),
    index=False
)


beta_5b_df.to_excel(
    os.path.join(
        output_dir,
        "Figure5b_Bayesian_coefficients.xlsx"
    ),
    index=False
)


summary_5b.to_csv(
    os.path.join(
        output_dir,
        "Figure5b_model_summary.csv"
    )
)


capacity_opportunity.to_csv(
    os.path.join(
        output_dir,
        "Figure5b_high_capacity_high_gap.csv"
    ),
    index=False
)


need_priority.to_csv(
    os.path.join(
        output_dir,
        "Figure5b_high_need_high_gap.csv"
    ),
    index=False
)


strategic_priority.to_csv(
    os.path.join(
        output_dir,
        "Figure5b_strategic_priority.csv"
    ),
    index=False
)


# ============================================================
# 24. Final summary
# ============================================================

print("\n" + "=" * 65)
print("Figure 5b analysis completed")
print("=" * 65)

print(
    f"""
Countries included       : {len(model_df)}
Predictors included      : {len(factor_names)}
MCMC chains              : 4
Sampling cores           : 1
Tune iterations          : 2000
Posterior draws per chain: 2000
Total posterior draws    : 8000
Divergences              : {divergences}

Output directory:
{output_dir}
"""
)