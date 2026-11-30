#!/usr/bin/env python
# coding: utf-8

# In[1]:


# 02 - Correlation and linear regression
# Hypothesis: regions where PM2.5 delays green-up more also show a stronger
# PM2.5-associated decline in SIF (a proxy for photosynthesis).

import itertools
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path
Path("figures").mkdir(exist_ok=True)


df = pd.read_csv("DataFinalProject.txt", sep="\t")
df = df.rename(columns={f"{o}_pm25": o for o in ["gud_ground", "sif_ground"]})
VARS = ["gud_ground", "sif_ground"]

# Pearson and Spearman
rows = []
for a, b in itertools.combinations(VARS, 2):
    pr, pp = stats.pearsonr(df[a], df[b])
    sr, sp = stats.spearmanr(df[a], df[b])
    rows.append([a, b, pr, pp, sr, sp])
corr = pd.DataFrame(rows, columns=["var1", "var2", "pearson_r", "pearson_p",
                                   "spearman_rho", "spearman_p"])
print(corr.round(4))
corr.round(4).to_csv("figures/correlations.csv", index=False)

# Linear regression on the hypothesis pair (GUD sensitivity -> SIF sensitivity)
PAIRS = [("gud_ground", "sif_ground")]
reg_rows = []
for x, y in PAIRS:
    res = stats.linregress(df[x], df[y])
    reg_rows.append([x, y, res.slope, res.intercept, res.rvalue**2, res.pvalue, res.stderr])
reg = pd.DataFrame(reg_rows, columns=["x", "y", "slope", "intercept", "r_squared", "p_value", "slope_se"])
print(reg.round(4))
reg.round(4).to_csv("figures/regressions.csv", index=False)


# Scatter plot with regression line and correlation coefficients
def scatter_with_fit(x, y, fname):
    res = stats.linregress(df[x], df[y])
    pr, pearson_p = stats.pearsonr(df[x], df[y])
    sr, spearman_p = stats.spearmanr(df[x], df[y])
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(df[x], df[y], color="steelblue", edgecolor="black", zorder=3)
    xs = [df[x].min(), df[x].max()]
    ax.plot(xs, [res.intercept + res.slope * v for v in xs], color="red")
    for _, r in df.iterrows():
        ax.annotate(r["region"].replace(" China", ""), (r[x], r[y]), fontsize=6,
                    xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel(x.replace("_", " ") + " sensitivity to PM2.5")
    ax.set_ylabel(y.replace("_", " ") + " sensitivity to PM2.5")
    ax.text(0.03, 0.05,
        f"Pearson r = {pr:.2f} (p = {pearson_p:.4f})\n"
        f"Spearman ρ = {sr:.2f} (p = {spearman_p:.2f})",
        transform=ax.transAxes, fontsize=8,
        bbox=dict(facecolor="white", alpha=0.8))
    plt.tight_layout()
    plt.savefig(fname, dpi=300)
    plt.show()

scatter_with_fit("gud_ground", "sif_ground", "figures/fig2_scatter_ground.png")


# In[ ]:




