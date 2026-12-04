# %% [markdown]
# # Report figures -- Phase 01
# Run these cells at the end of 00_data_understanding.ipynb after Run All.
# Set FIGURES_DIR to the images directory next to credit-risk-report.tex.
# These charts document the original descriptive audit (full labeled data),
# not the training-only exploratory analysis planned for Phase 02.

# %%
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# EDIT this path if credit-risk-report.tex is not directly in PROJECT_ROOT.
LATEX_DIR = PROJECT_ROOT
FIGURES_DIR = LATEX_DIR / "images"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
BLUE = "#244B72"
TEAL = "#278779"
ORANGE = "#C36A37"


def save_report_figure(fig, filename):
    fig.tight_layout()
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.show()
    plt.close(fig)
    print(f"Saved: {path}")

# %%
# Figure 1: explicit missing-value rates (top 20)
missing = (df.isna().mean().mul(100)
           .sort_values(ascending=False).head(20).sort_values())
fig, ax = plt.subplots(figsize=(9, 7))
bars = ax.barh(missing.index, missing.values, color=BLUE)
ax.bar_label(bars, labels=[f"{v:.1f}%" for v in missing], padding=3, fontsize=8)
ax.set(xlabel="Missing values (%)", ylabel="", xlim=(0, 82))
ax.grid(axis="y", visible=False)
sns.despine(ax=ax, left=True)
save_report_figure(fig, "phase01_missing_values.png")

# %%
# Figure 2: conditional missingness and special employment code
conditional = (df.assign(
    Occupation_missing=df["OCCUPATION_TYPE"].isna(),
    Employment_special=df["DAYS_EMPLOYED"].eq(365243))
    .groupby("NAME_INCOME_TYPE", observed=True)
    .agg(Occupation_missing=("Occupation_missing", "mean"),
         Employment_special=("Employment_special", "mean"),
         Count=("NAME_INCOME_TYPE", "size"))
    .sort_values("Occupation_missing"))
y = np.arange(len(conditional))
fig, ax = plt.subplots(figsize=(10, 5.6))
ax.barh(y - .19, conditional["Occupation_missing"] * 100,
        height=.36, color=BLUE, label="Occupation missing")
ax.barh(y + .19, conditional["Employment_special"] * 100,
        height=.36, color=ORANGE, label="Employment code 365243")
ax.set_yticks(y, [f"{name} (n={count:,})"
                  for name, count in conditional["Count"].items()])
ax.set(xlabel="Share within income category (%)", xlim=(0, 106))
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right", frameon=True)
sns.despine(ax=ax, left=True)
save_report_figure(fig, "phase01_conditional_missingness.png")

# %%
# Figure 3: income distribution on a log axis (no clipping or imputation)
income = df["AMT_INCOME_TOTAL"].dropna()
positive_income = income[income > 0]
assert len(positive_income) == len(income), "Log plot needs positive incomes"
bins = np.geomspace(positive_income.min(), positive_income.max(), 60)
fig, ax = plt.subplots(figsize=(8.8, 4.6))
ax.hist(positive_income, bins=bins, color=BLUE, edgecolor="white", linewidth=.45)
ax.set_xscale("log")
ax.axvline(income.median(), color=TEAL, linestyle="--", linewidth=1.6,
           label=f"Median = {income.median():,.0f}")
ax.axvline(income.mean(), color=ORANGE, linestyle=":", linewidth=1.6,
           label=f"Mean = {income.mean():,.0f}")
ax.set(xlabel="Total income (dataset monetary units, log scale)",
       ylabel="Number of applications")
ax.legend(frameon=False)
sns.despine(ax=ax)
save_report_figure(fig, "phase01_income_distribution.png")

# %%
# Figure 4: class distribution
counts = df[TARGET_COL].value_counts().reindex([0, 1])
fig, ax = plt.subplots(figsize=(7, 4.3))
bars = ax.bar(["0 — Other cases", "1 — Payment difficulties"],
              counts.values, color=[BLUE, ORANGE], width=.56)
ax.bar_label(bars, labels=[f"{n:,}\n({n / counts.sum():.2%})"
                           for n in counts], padding=5)
ax.set(ylabel="Number of applications", ylim=(0, counts.max()*1.18))
ax.grid(axis="x", visible=False)
sns.despine(ax=ax)
save_report_figure(fig, "phase01_target_distribution.png")

# %%
# Figure 5: stratified partition class proportions
partitions = {"Training": train_df, "Validation": val_df,
              "Internal test": internal_test_df}
labels = list(partitions)
positive = np.array([d[TARGET_COL].mean()*100 for d in partitions.values()])
negative = 100 - positive
fig, ax = plt.subplots(figsize=(9, 3.5))
y = np.arange(len(labels))
ax.barh(y, negative, color=BLUE, label="Class 0", height=.55)
ax.barh(y, positive, left=negative, color=ORANGE, label="Class 1", height=.55)
for i, (neg, pos) in enumerate(zip(negative, positive)):
    ax.text(neg/2, i, f"{neg:.2f}%", ha="center", va="center", color="white")
    ax.text(neg+pos/2, i, f"{pos:.2f}%", ha="center", va="center",
            color="white", fontsize=8)
ax.set_yticks(y, [f"{name} (n={len(partitions[name]):,})" for name in labels])
ax.invert_yaxis()
ax.set(xlabel="Class proportion (%)", xlim=(0, 100))
ax.grid(False)
ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.18), ncol=2, frameon=False)
sns.despine(ax=ax, left=True)
save_report_figure(fig, "phase01_split_distribution.png")

# %%
expected = ["phase01_missing_values.png", "phase01_conditional_missingness.png",
            "phase01_income_distribution.png", "phase01_target_distribution.png",
            "phase01_split_distribution.png"]
for name in expected:
    print(f"{'OK' if (FIGURES_DIR / name).is_file() else 'MISSING'}: {name}")
