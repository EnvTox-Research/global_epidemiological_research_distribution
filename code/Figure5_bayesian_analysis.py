###############################################################
# Figure 5a
# Bayesian negative binomial regression
# Geographic determinants of environmental epidemiological
# research activity
###############################################################

# ============================================================
# 1. Import packages and data
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pymc as pm
import arviz as az

from statsmodels.stats.outliers_influence import (
    variance_inflation_factor
)

# Input
file = r"../data/bayesian.csv"
df = pd.read_csv(file)

print("Data shape:", df.shape)
print(df.head())


# ============================================================
# 2. Construct the dependent variable
# ============================================================
# Number of unique epidemiological studies conducted
# in each country

df["studies"] = (
    df["n_unique_studies"]
    .fillna(0)
    .astype(int)
)

print("\nOutcome summary")
print("------------------------------")
print("Countries =", len(df))
print("Total studies =", df["studies"].sum())
print("Zero-study countries =", (df["studies"] == 0).sum())
print(
    "Zero proportion =",
    round((df["studies"] == 0).mean(), 3)
)


# ============================================================
# 3. Construct research capacity
# ============================================================
# Scientific publications per capita on the log scale:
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
) / df["ln_articles_per_capita"].std(ddof=1)


# ============================================================
# 4. Define main model variables
# ============================================================

predictors = {

    # Research need
    "GBD burden":
        "z_ln(GBD)",

    "PM2.5":
        "z_PM25_2023",

    # Demography
    "Population density":
        "z_Ln(population_density)",

    "Population":
        "z_Ln(population)",

    # Economic capacity
    "GDP":
        "z_Ln(GDP)",

    # Industrial context
    "Industry share":
        "z_Industry (including construction), value added (% of GDP)",

    "Industry value added":
        "z_Ln_Industry (including construction), value",

    # Research capacity
    "Research capacity":
        "z_articles_per_capita",
}

factor_names = list(predictors.keys())
variable_names = list(predictors.values())


# ============================================================
# 5. Prepare complete-case dataset
# ============================================================

model_cols = (
    ["iso3", "country", "studies"]
    + variable_names
)

model_df = (
    df[model_cols]
    .dropna()
    .copy()
    .reset_index(drop=True)
)

print("\nModel dataset")
print("------------------------------")
print("Countries used =", len(model_df))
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
# 6. Multicollinearity diagnostics
# ============================================================

X_vif = model_df[
    variable_names
].copy()

vif_df = pd.DataFrame({
    "Factor": factor_names,
    "VIF": [
        variance_inflation_factor(
            X_vif.values,
            i
        )
        for i in range(X_vif.shape[1])
    ]
})

vif_df = (
    vif_df
    .sort_values(
        "VIF",
        ascending=False
    )
    .reset_index(drop=True)
)

print("\nVariance inflation factors")
print("------------------------------")
print(vif_df.round(3).to_string(index=False))


# Correlation matrix for variables most likely to be correlated
focus_vars = [
    "z_Ln(GDP)",
    "z_Ln(population)",
    "z_Industry (including construction), value added (% of GDP)",
    "z_Ln_Industry (including construction), value",
    "z_articles_per_capita"
]

corr_focus = (
    model_df[focus_vars]
    .corr()
    .round(3)
)

print("\nCorrelation matrix")
print("------------------------------")
print(corr_focus)


# ============================================================
# 7. Prepare model matrices
# ============================================================

X = model_df[
    variable_names
].to_numpy()

y = model_df[
    "studies"
].to_numpy()

print("\nModel dimensions")
print("------------------------------")
print("X shape:", X.shape)
print("y shape:", y.shape)
print("Mean study count:", round(y.mean(), 3))
print("Variance:", round(y.var(ddof=1), 3))


# ============================================================
# 8. Bayesian negative binomial regression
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
# beta therefore represents the expected change in log study
# count associated with a 1-SD increase in the predictor.
# ============================================================

coords = {
    "country": model_df["iso3"].values,
    "predictor": factor_names
}

with pm.Model(coords=coords) as nb_model:

    # Predictor matrix
    X_data = pm.Data(
        "X",
        X,
        dims=("country", "predictor")
    )

    # Intercept
    intercept = pm.Normal(
        "intercept",
        mu=np.log(y.mean() + 0.1),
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
    eta = (
        intercept
        +
        pm.math.dot(
            X_data,
            beta
        )
    )

    # Log link
    mu = pm.math.exp(
        eta
    )

    # Observed study counts
    y_obs = pm.NegativeBinomial(
        "y_obs",
        mu=mu,
        alpha=alpha,
        observed=y,
        dims="country"
    )

    # MCMC sampling
    trace = pm.sample(
        draws=2000,
        tune=2000,
        chains=4,
        cores=1,
        target_accept=0.95,
        random_seed=42,
        return_inferencedata=True
    )


# ============================================================
# 9. Model convergence summary
# ============================================================

summary = az.summary(
    trace,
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
print(summary)


# ============================================================
# 10. Extract posterior coefficients
# ============================================================

posterior_beta = trace.posterior["beta"]

results = []

for factor in factor_names:

    samples = (
        posterior_beta
        .sel(predictor=factor)
        .values
        .flatten()
    )

    # Posterior mean
    beta_mean = samples.mean()

    # 95% highest-density credible interval
    hdi = az.hdi(
        samples,
        prob=0.95
    )

    lower = hdi[0]
    upper = hdi[1]

    # Posterior directional probabilities
    p_positive = np.mean(
        samples > 0
    )

    p_negative = np.mean(
        samples < 0
    )

    # Incidence-rate ratio
    #
    # IRR = exp(beta)
    #
    # Because predictors are standardized,
    # IRR represents the multiplicative change in expected
    # study count associated with a 1-SD increase in predictor.

    irr = np.exp(
        beta_mean
    )

    irr_lower = np.exp(
        lower
    )

    irr_upper = np.exp(
        upper
    )

    results.append({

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


beta_df = pd.DataFrame(
    results
)

print("\nBayesian coefficient estimates")
print("------------------------------")
print(
    beta_df
    .round(3)
    .to_string(index=False)
)


# ============================================================
# 11. Figure 5a
# Bayesian coefficient forest plot
# ============================================================

plot_df = (
    beta_df
    .sort_values(
        "Beta",
        ascending=True
    )
    .reset_index(drop=True)
)

y_pos = np.arange(
    len(plot_df)
)

# Asymmetric 95% credible intervals
xerr = np.vstack([
    plot_df["Beta"]
    -
    plot_df["CrI_lower"],

    plot_df["CrI_upper"]
    -
    plot_df["Beta"]
])


fig, ax = plt.subplots(
    figsize=(6.5, 4.5)
)

# Posterior mean and 95% CrI
ax.errorbar(
    plot_df["Beta"],
    y_pos,
    xerr=xerr,
    fmt="o",
    capsize=3,
    linewidth=1.5
)

# Null-effect reference line
ax.axvline(
    x=0,
    linestyle="--",
    linewidth=1
)

ax.set_yticks(
    y_pos
)

ax.set_yticklabels(
    plot_df["Factor"]
)

ax.set_xlabel(
    "Standardized regression coefficient (β)"
)

ax.set_ylabel("")

ax.spines[
    "top"
].set_visible(False)

ax.spines[
    "right"
].set_visible(False)

plt.tight_layout()


# ============================================================
# 12. Save outputs
# ============================================================

beta_df.to_csv(
    r"../results/Figure5/Figure5a_Bayesian_coefficients.csv",
    index=False
)

beta_df.to_excel(
    "../results/Figure5/Figure5a_Bayesian_coefficients.xlsx",
    index=False
)

vif_df.to_csv(
    "../results/Figure5/Figure5a_VIF.csv",
    index=False
)

corr_focus.to_csv(
    "../results/Figure5/Figure5a_correlation_matrix.csv"
)

summary.to_csv(
    "../results/Figure5/Figure5a_model_summary.csv"
)

fig.savefig(
    "../results/Figure5/Figure5a_Bayesian_forest.pdf",
    bbox_inches="tight"
)

fig.savefig(
    "../results/Figure5/Figure5a_Bayesian_forest.png",
    dpi=600,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 13. Final model summary
# ============================================================

print("\n" + "=" * 60)
print("Figure 5a analysis completed")
print("=" * 60)

print(
    f"""
Countries included : {len(model_df)}
Predictors included: {len(factor_names)}
MCMC chains        : 4
Tuning iterations  : 2000
Posterior draws    : 2000 per chain
95% CrI            : Highest-density credible interval
"""
)

print("Output files:")
print("  Figure5a_Bayesian_coefficients.csv")
print("  Figure5a_Bayesian_coefficients.xlsx")
print("  Figure5a_VIF.csv")
print("  Figure5a_correlation_matrix.csv")
print("  Figure5a_model_summary.csv")
print("  Figure5a_Bayesian_forest.pdf")
print("  Figure5a_Bayesian_forest.png")