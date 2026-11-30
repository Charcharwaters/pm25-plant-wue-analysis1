#!/usr/bin/env python
# coding: utf-8

# In[3]:


# 03 - PCA and k-means clustering

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from pathlib import Path
Path("figures").mkdir(exist_ok=True)


df = pd.read_csv("DataFinalProject.txt", sep="\t")
df = df.rename(columns={f"{o}_pm25": o for o in ["gud_ground", "sif_ground"]})
VARS = ["gud_ground", "sif_ground", "gud_ground_temp", "sif_ground_temp","gud_ground_precip", "sif_ground_precip","gud_ground_rad", "sif_ground_rad"]
X = StandardScaler().fit_transform(df[VARS])
pca = PCA()
scores = pca.fit_transform(X)
print("Explained variance ratio:", pca.explained_variance_ratio_.round(3))
loadings = pd.DataFrame(pca.components_.T, index=VARS,
                        columns=[f"PC{i+1}" for i in range(len(VARS))])
print(loadings.round(3))
loadings.round(3).to_csv("figures/pc_loadings.csv")
loadings[["PC1", "PC2"]].plot(kind="bar", figsize=(9, 5), edgecolor="black")
plt.ylabel("Weight")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("figures/supp_pc_weights.png", dpi=300)
plt.show()

# Choose k: silhouette score for k = 2..8 (9 samples total)
ks = list(range(2,9))
sil = []
for k in ks:
    km = KMeans(n_clusters=k, n_init=50, random_state=0).fit(X)
    sil.append(silhouette_score(X, km.labels_))
print(dict(zip(ks, np.round(sil, 3))))
plt.figure(figsize=(5, 4))
plt.bar([str(k) for k in ks], sil, edgecolor="black", color="steelblue")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Silhouette score")
plt.tight_layout()
plt.savefig("figures/supp_optimal_k.png", dpi=300)
plt.show()
best_k = ks[int(np.argmax(sil))]
print("Best k:", best_k)

# Final clustering
km = KMeans(n_clusters=best_k, n_init=50, random_state=0).fit(X)
df["cluster"] = km.labels_
print(df[["region", "zone", "cluster"]])
df.to_csv("figures/clustered_data.csv", index=False)

# Figure 3: PC1 vs PC2, color = zone (known category), marker shape = cluster
colors = {"North": "tab:blue", "South": "tab:orange", "Plateau": "tab:green"}
markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
fig, ax = plt.subplots(figsize=(6, 5))
for i, r in df.iterrows():
    ax.scatter(scores[i, 0], scores[i, 1], color=colors[r["zone"]],
               marker=markers[r["cluster"]], s=90, edgecolor="black")
    ax.annotate(r["region"].replace(" China", ""), (scores[i, 0], scores[i, 1]),
                fontsize=7, xytext=(4, 4), textcoords="offset points")
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
from matplotlib.lines import Line2D
handles = [Line2D([], [], marker="o", color=c, linestyle="", label=z) for z, c in colors.items()]
handles += [Line2D([], [], marker=markers[c], color="gray", linestyle="", label=f"Cluster {c}")
            for c in range(best_k)]
ax.legend(handles=handles, fontsize=8)
plt.tight_layout()
plt.savefig("figures/fig3_pca.png", dpi=300)
plt.show()


# In[ ]:




