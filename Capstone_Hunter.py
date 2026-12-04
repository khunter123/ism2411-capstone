"""
 ISM2411 Capstone — Retail Store Sales Analysis
 Author: Hunter
 Date: 2026-12-04

 Business Questions:
 1. Which product category drove the most revenue, and was that consistent across all four regions?
 2. Is there a seasonal pattern? Which months are strongest vs the annual average?
 3. Which region has the highest average order value, and is it more orders or higher spend per order?

AI Disclosure: I used AI to help write and correct the code, check that my repo was visible and that I met all assignment requirements, as well to help walk me through publishing my video to youtube.
"""

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # saves PNGs without needing a display; remove to see pop-ups
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs("charts", exist_ok=True)

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_retail.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# ── 2. CLEAN ──────────────────────────────────────────────────
# Standardize column names (spaces/capitals break attribute access)
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Parse order_date. Raw file mixes formats (2025-01-05, 01/14/2025,
# "January 5 2025") and junk ("pending", "unknown", "00/00/0000", "2025-13-01").
# Unparseable values become NaT.
df["order_date"] = pd.to_datetime(df["order_date"], format="mixed", errors="coerce")

# Drop rows with no usable date.
# Reason: revenue can't be placed in a month/quarter without an order date.
df = df.dropna(subset=["order_date"])

# unit_price is text like "$1,299.00" / "-$45.00": strip "$" and "," then convert
df["unit_price"] = (
    df["unit_price"].str.replace("$", "", regex=False).str.replace(",", "", regex=False).astype(float)
)

# Negative unit_price = returns. Keep them in their own table, remove from sales.
# Reason: sales analysis should reflect forward revenue; returns are analyzed separately.
returns = df[df["unit_price"] < 0].copy()
df = df[df["unit_price"] >= 0]

# Impossible quantities: 9999 is a placeholder, 0 means no units were sold.
# Reason: either would distort revenue totals / averages.
df = df[(df["quantity_sold"] != 9999) & (df["quantity_sold"] != 0)]

# Missing quantity -> median (about 2% of rows, so aggregate impact is small)
df["quantity_sold"] = df["quantity_sold"].fillna(df["quantity_sold"].median())

# Missing region -> "Unknown".
# Reason: dropping would lose real sales; "Unknown" keeps revenue totals honest.
df["region"] = df["region"].fillna("Unknown")

# Category typos: fix case and spaces first, then the two misspellings
# value_counts() revealed ("Electronix", "Furnitu Re").
df["product_category"] = df["product_category"].str.strip().str.title()
df["product_category"] = df["product_category"].replace(
    {"Electronix": "Electronics", "Furnitu Re": "Furniture"}
)
print(df["product_category"].value_counts())  # should show exactly 8 categories

# Remove exact duplicate rows (done last so case/space fixes expose hidden duplicates)
df = df.drop_duplicates()
print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["revenue"] = df["unit_price"] * df["quantity_sold"]
df["month"] = df["order_date"].dt.month
df["quarter"] = df["order_date"].dt.quarter

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nRevenue by region:")
print(df.groupby("region")["revenue"].sum().sort_values(ascending=False))


def save_chart(filename):
    """Checklist formatting: layout, save BEFORE show, close."""
    plt.tight_layout()
    plt.savefig(f"charts/{filename}", dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()


# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Q1: Which product category drove the most revenue, and was it consistent across regions?
known = df[df["region"] != "Unknown"]
cat_region = known.pivot_table(index="product_category", columns="region",
                               values="revenue", aggfunc="sum")
cat_region["Total"] = cat_region.sum(axis=1)
cat_region = cat_region.sort_values("Total", ascending=False)
print(cat_region.round(0))
print("Top category by region:\n", cat_region.drop(columns="Total").idxmax())
print("Share of total (%):\n", (cat_region["Total"] / cat_region["Total"].sum() * 100).round(1))

cat_region.drop(columns="Total").plot(kind="bar", figsize=(10, 6))
plt.title("Revenue by Product Category and Region")
plt.xlabel("Product Category")
plt.ylabel("Revenue ($)")
plt.xticks(rotation=45, ha="right")
save_chart("q1_category_region.png")
# Finding: Electronics led every region and generated $803,716 (40.7% of known-region revenue), with the West alone accounting for $314,789—showing that overall sales rely heavily on Electronics and especially West Coast demand.


# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Q2: Is there a seasonal pattern? Which months are strongest vs the annual average?
monthly = df.groupby("month")["revenue"].sum()
avg = monthly.mean()
print(monthly.round(0))
print("Monthly average:", round(avg, 0))
print("% vs average:\n", ((monthly / avg - 1) * 100).round(1))

plt.figure(figsize=(9, 5))
monthly.plot(kind="line", marker="o")
plt.axhline(avg, linestyle="--", color="gray", label="Monthly average")
plt.title("Total Revenue by Month, 2025")
plt.xlabel("Month (1 = January)")
plt.ylabel("Revenue ($)")
plt.legend()
save_chart("q2_monthly_seasonality.png")
# Finding: Monthly revenue averaged about $168,927 and peaked in December at $216,243 (+28.0% above average) versus a January low of $123,577 (-26.8%), showing strong Q4 holiday momentum after a slow start to the year.


# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Q3: Which region has the highest average order value, and is it more orders or higher spend per order?
known = df[df["region"] != "Unknown"]
reg = known.groupby("region").agg(order_count=("revenue", "count"),
                                  avg_order_value=("revenue", "mean"),
                                  avg_unit_price=("unit_price", "mean"),
                                  avg_quantity=("quantity_sold", "mean"),
                                  total_revenue=("revenue", "sum"))
print(reg.round(2))

reg["avg_order_value"].sort_values().plot(kind="barh")
plt.title("Average Order Value by Region")
plt.xlabel("Average Order Value ($)")
plt.ylabel("Region")
save_chart("q3_region_aov.png")
# Finding: The West had the highest average order value at $482.75—driven primarily by a higher average unit price ($230.50) rather than order volume or quantity per order, meaning customers there buy pricier items per transaction.


# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")