# Step 1. import
import pandas as pd
import os

###############################################
#     disease burden score calculation
###############################################

# Step 2. import GBD data
input_file = r"../data/environmental risk.csv"
df_gbd = pd.read_csv(input_file)

# Step 3. GBD score calculation
country_burden_score = (
    df_gbd
    .groupby(
        "location_name",
        as_index=False
    )
    ["val"]
    .sum()
)

# Step 4. Rename
country_burden_score = country_burden_score.rename(
    columns={
        "location_name":"Country",
        "val":"Environmental_occupational_DALYs_rate_score"
    }
)

# step 5. normalization
burden_col = "Environmental_occupational_DALYs_rate_score"
country_burden_score["GBD_burden_index"] = (
    country_burden_score[burden_col]
    -
    country_burden_score[burden_col].min()
)/(
    country_burden_score[burden_col].max()
    -
    country_burden_score[burden_col].min()
)
print(country_burden_score.head())

# Step 6. save
output_file = r"../data/GBD_Environmental_Occupational_Burden_Score_2023_index.csv"
country_burden_score.to_csv(
    output_file,
    index=False
)
print("finished:")
print(output_file)

###############################################
#             mismatch calculation
###############################################
# Step 7. import data
RES_file = r"../data/research attention score.csv"
GBD_file = r"../data/GBD_Environmental_Occupational_Burden_Score_2023_index.csv"

RES_df = pd.read_csv(RES_file)
GBD_df = pd.read_csv(GBD_file)

print("Data shape:(RES/DBS)")
print(RES_df.shape + GBD_df.shape)

RES_df.head()
print("------------------------------")
GBD_df.head()

# Step 8. merge
mismatch_df = pd.merge(
    GBD_df,
    RES_df[
        [
            "Country",
            "index"
        ]
    ],
    on="Country",
    how="left"
)
print("Merged data shape:")
print(mismatch_df.shape)
print(mismatch_df.head())

# Step 9. fill with NA
mismatch_df["index"] = (
    mismatch_df["index"]
    .fillna(0)
)

# Step 10. Calculate mismatch score
mismatch_df["Mismatch_score"] = (
    mismatch_df["GBD_burden_index"]
    -
    mismatch_df["index"]
)
mismatch_df = mismatch_df.rename(
    columns={
        "index": "Research_attention_index"
    }
)
print(mismatch_df.head())

# Step 11. save
output_file = r"../data/Global_Environmental_Health_Research_Burden_Mismatch_2023.csv"
mismatch_df.to_csv(
    output_file,
    index=False
)


print("Saved:")
print(output_file)








