"""
============================================================
Task 1: Data Cleaning & Preprocessing
Dataset : Retail Sales Data (Intermediate)
Internship : SoftNexis Data Science Programme
============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings("ignore")

# ── Output folder ────────────────────────────────────────
os.makedirs("outputs", exist_ok=True)

# ─────────────────────────────────────────────────────────
# STEP 1 — DATA INGESTION
# ─────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 1 — DATA INGESTION")
print("=" * 60)

df = pd.read_csv("retail_sales_raw.csv")
print(f"Shape      : {df.shape}")
print(f"Columns    : {list(df.columns)}")
print("\nFirst 5 rows:")
print(df.head())
print("\nData types & non-null counts:")
print(df.info())
print("\nBasic statistics:")
print(df.describe(include="all"))

# ─────────────────────────────────────────────────────────
# STEP 2 — DEDUPLICATION
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 2 — DEDUPLICATION")
print("=" * 60)

n_before = len(df)
print(f"Duplicate rows found : {df.duplicated().sum()}")
df = df.drop_duplicates()
print(f"Rows before : {n_before}  |  Rows after : {len(df)}")

# ─────────────────────────────────────────────────────────
# STEP 3 — COLUMN MANAGEMENT
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3 — COLUMN MANAGEMENT")
print("=" * 60)

# Rename for clarity (already clear in this dataset; kept as demo)
df = df.rename(columns={"sales": "sales_raw", "date": "sale_date"})

# Logical column order
df = df.reindex(columns=["sale_date", "store_id", "item_id",
                          "region", "quantity", "discount", "sales_raw"])
print("Columns after management:", list(df.columns))

# ─────────────────────────────────────────────────────────
# STEP 4 — MISSING VALUE HANDLING
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4 — MISSING VALUE HANDLING")
print("=" * 60)

missing = df.isna().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_df = pd.DataFrame({"missing_count": missing,
                            "missing_pct": missing_pct})
print(missing_df[missing_df["missing_count"] > 0])

# Visualise missingness
plt.figure(figsize=(10, 4))
sns.heatmap(df.isna(), cbar=False, yticklabels=False, cmap="YlOrRd")
plt.title("Missingness Matrix — Before Cleaning")
plt.tight_layout()
plt.savefig("outputs/01_missingness_before.png", dpi=120)
plt.close()
print("  [saved] outputs/01_missingness_before.png")

# Strategy:
#   store_id / item_id / region  → categorical → fill with mode
#   quantity                     → numerical   → fill with median
#   discount                     → numerical   → fill with 0 (no discount)
#   sales_raw                    → clean later after type conversion

for col in ["store_id", "item_id", "region"]:
    mode_val = df[col].mode()[0]
    df[col] = df[col].fillna(mode_val)

df["quantity"] = df["quantity"].fillna(df["quantity"].median())
df["discount"] = df["discount"].fillna(0)

print("\nMissing after imputation:")
print(df.isna().sum())

# ─────────────────────────────────────────────────────────
# STEP 5 — DATA TYPE CORRECTION
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5 — DATA TYPE CORRECTION")
print("=" * 60)

# 5a. Parse dates
df["sale_date"] = pd.to_datetime(df["sale_date"], errors="coerce")
print(f"sale_date dtype : {df['sale_date'].dtype}")

# 5b. Strip '$' and convert sales to float
df["sales"] = pd.to_numeric(
    df["sales_raw"].astype(str).str.replace("$", "", regex=False),
    errors="coerce"
)
# Fill remaining NaN sales with median
df["sales"] = df["sales"].fillna(df["sales"].median())
df.drop(columns=["sales_raw"], inplace=True)

# 5c. quantity and discount → int (use pandas nullable Int64 to be safe)
df["quantity"] = df["quantity"].round().astype("Int64")
df["discount"] = df["discount"].round().astype("Int64")

print(df.dtypes)

# ─────────────────────────────────────────────────────────
# STEP 6 — FORMAT STANDARDISATION
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 6 — FORMAT STANDARDISATION")
print("=" * 60)

# Normalise store_id  (s001 → S001, 'S 002' → S002)
df["store_id"] = (df["store_id"]
                  .str.upper()
                  .str.replace(" ", "", regex=False))

# Normalise item_id   (item_a → Item_A)
df["item_id"] = df["item_id"].str.title()

# Standardise region variants
region_map = {
    "north": "North", "south": "South",
    "east":  "East",  "west":  "West",
    "SOUTH": "South", "north": "North",
}
df["region"] = df["region"].replace(region_map).str.strip().str.title()

# Remove invalid quantity values (negative or impossibly large)
invalid_qty = df["quantity"] <= 0
print(f"Invalid quantity rows removed: {invalid_qty.sum()}")
df = df[~invalid_qty]

print("\nUnique store_id  :", sorted(df["store_id"].unique()))
print("Unique item_id   :", sorted(df["item_id"].unique()))
print("Unique region    :", sorted(df["region"].unique()))

# ─────────────────────────────────────────────────────────
# VALIDATION ASSERTIONS
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("VALIDATION ASSERTIONS")
print("=" * 60)

assert df.duplicated().sum() == 0,          "Duplicates still present!"
assert df.isna().sum().sum() == 0,          "Missing values still present!"
assert (df["quantity"] > 0).all(),          "Invalid quantities present!"
assert (df["sales"] > 0).all(),             "Non-positive sales values!"
assert df["sale_date"].isna().sum() == 0,   "Unparsed dates!"
print("All assertions passed ✅")

# ─────────────────────────────────────────────────────────
# EXPLORATORY VISUALISATIONS ON CLEAN DATA
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("GENERATING VISUALISATIONS")
print("=" * 60)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Retail Sales — Post-Cleaning EDA", fontsize=14, fontweight="bold")

# 1. Sales distribution
axes[0, 0].hist(df["sales"], bins=30, color="#4C72B0", edgecolor="white")
axes[0, 0].set_title("Sales Distribution")
axes[0, 0].set_xlabel("Sales ($)")
axes[0, 0].set_ylabel("Count")

# 2. Sales by region
region_sales = df.groupby("region")["sales"].sum().sort_values(ascending=False)
region_sales.plot(kind="bar", ax=axes[0, 1], color="#DD8452", edgecolor="white")
axes[0, 1].set_title("Total Sales by Region")
axes[0, 1].set_ylabel("Total Sales ($)")
axes[0, 1].tick_params(axis="x", rotation=0)

# 3. Monthly sales trend
df["month"] = df["sale_date"].dt.to_period("M")
monthly = df.groupby("month")["sales"].sum()
monthly.plot(ax=axes[1, 0], color="#55A868", marker="o", linewidth=2)
axes[1, 0].set_title("Monthly Sales Trend")
axes[1, 0].set_ylabel("Total Sales ($)")
axes[1, 0].tick_params(axis="x", rotation=45)

# 4. Sales by item
item_sales = df.groupby("item_id")["sales"].sum().sort_values(ascending=False)
item_sales.plot(kind="bar", ax=axes[1, 1], color="#C44E52", edgecolor="white")
axes[1, 1].set_title("Total Sales by Item")
axes[1, 1].set_ylabel("Total Sales ($)")
axes[1, 1].tick_params(axis="x", rotation=0)

plt.tight_layout()
plt.savefig("outputs/02_eda_charts.png", dpi=120)
plt.close()
print("  [saved] outputs/02_eda_charts.png")

# ─────────────────────────────────────────────────────────
# SAVE CLEAN DATASET
# ─────────────────────────────────────────────────────────
df.drop(columns=["month"], inplace=True)
df.to_csv("outputs/cleaned_retail_sales.csv", index=False)
print("\n  [saved] outputs/cleaned_retail_sales.csv")

print("\n" + "=" * 60)
print(f"FINAL CLEAN DATASET SHAPE : {df.shape}")
print("=" * 60)
print(df.head())
