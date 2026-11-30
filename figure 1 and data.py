#!/usr/bin/env python
# coding: utf-8
##MEAN MEDIAN AND STANDARD DEVIATION OF EACH VARIABLE AND HISTOGRAM##
#Data: PM2.5 sensitivites of green-up date (GUD) and SIF for 9 regions of China, from "Delayed leaf green-up is associate with fine particulate air pollution in China" by Wendi Qu and others in 2025 Figure 1D-L source data.
# In[1]:


import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
df = pd.read_csv("DataFinalProject.txt", sep="\t")
df.columns = df.columns.str.strip()

Path("figures").mkdir(exist_ok=True)

VARS = [
    "gud_ground_pm25",
    "sif_ground_pm25",
    "gud_ground_temp",
    "sif_ground_temp",
    "gud_ground_precip",
    "sif_ground_precip",
    "gud_ground_rad",
    "sif_ground_rad"
]

missing = [v for v in VARS if v not in df.columns]

if missing:
    raise ValueError(f"Missing columns in dataset: {missing}")
data = df[VARS].apply(pd.to_numeric, errors="coerce")

print("Number of regions:", len(df))
print("Variables analyzed:", len(VARS))

# summary statistics #
summary = data.agg(["mean", "median", "std"]).T

summary.columns = ["Mean", "Median", "Standard Deviation"]

print("\nDescriptive Statistics:")
print(summary.round(4))

summary.round(4).to_csv(
    "figures/summary_statistics_all_8_variables.csv"
)

#  FIGURE 1

LABELS = {
    "gud_ground_pm25": "Ground GUD sensitivity to PM2.5",
    "sif_ground_pm25": "Ground SIF sensitivity to PM2.5",
    "gud_ground_temp": "Ground GUD sensitivity to temperature",
    "sif_ground_temp": "Ground SIF sensitivity to temperature",
    "gud_ground_precip": "Ground GUD sensitivity to precipitation",
    "sif_ground_precip": "Ground SIF sensitivity to precipitation",
    "gud_ground_rad": "Ground GUD sensitivity to radiation",
    "sif_ground_rad": "Ground SIF sensitivity to radiation"
}

MAIN_VARIABLES = [
    "gud_ground_pm25",
    "sif_ground_pm25"
]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

for ax, variable in zip(axes, MAIN_VARIABLES):

    values = data[variable]

    ax.hist(
        values,
        bins=5,
        edgecolor="black",
        color="steelblue"
    )

    ax.axvline(
        values.mean(),
        color="red",
        linestyle="--",
        label="Mean"
    )

    ax.set_xlabel(LABELS[variable])
    ax.set_ylabel("Number of regions")
    ax.legend()

plt.tight_layout()

plt.savefig(
    "figures/fig1_histograms.png",
    dpi=300
)

plt.show()


#  SUPPLEMENTARY FIGURE: OTHER SIX HISTOGRAMS


SUPPLEMENTARY_VARIABLES = [
    "gud_ground_temp",
    "sif_ground_temp",
    "gud_ground_precip",
    "sif_ground_precip",
    "gud_ground_rad",
    "sif_ground_rad"
]

fig, axes = plt.subplots(3, 2, figsize=(11, 12))

for ax, variable in zip(axes.ravel(), SUPPLEMENTARY_VARIABLES):

    values = data[variable]

    ax.hist(
        values,
        bins=5,
        edgecolor="black",
        color="steelblue"
    )

    ax.axvline(
        values.mean(),
        color="red",
        linestyle="--",
        label="Mean"
    )

    ax.set_title(LABELS[variable])
    ax.set_xlabel("Sensitivity coefficient")
    ax.set_ylabel("Number of regions")
    ax.legend()

plt.tight_layout()

plt.savefig(
    "figures/supplementary_histograms.png",
    dpi=300
)

plt.show()



