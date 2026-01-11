import numpy as np
import matplotlib.pyplot as plt
import umap
from sklearn.cluster import KMeans, AgglomerativeClustering

# ======================
# Load latent vectors
# ======================
Z = np.load("../results/latent_vectors_medium.npy")

# ======================
# UMAP embedding
# ======================
embedding = umap.UMAP(random_state=42).fit_transform(Z)

# ======================
# Clustering
# ======================
kmeans_labels = KMeans(n_clusters=5, random_state=42).fit_predict(Z)
agglo_labels = AgglomerativeClustering(n_clusters=5).fit_predict(Z)

# ======================
# Plot comparison
# ======================
fig, axs = plt.subplots(1, 2, figsize=(12, 5))

axs[0].scatter(embedding[:, 0], embedding[:, 1], c=kmeans_labels, cmap="tab10")
axs[0].set_title("Medium Task: CNN-VAE + KMeans")

axs[1].scatter(embedding[:, 0], embedding[:, 1], c=agglo_labels, cmap="tab10")
axs[1].set_title("Medium Task: CNN-VAE + Agglomerative")

for ax in axs:
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")

plt.tight_layout()
plt.savefig("../results/medium_clustering_umap.png")
plt.show()
