import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import umap

# ======================
# Load latent vectors
# ======================
Z = np.load("../results/latent_vectors.npy")

# ======================
# KMeans clustering
# ======================
labels = KMeans(n_clusters=5, random_state=42).fit_predict(Z)

# ======================
# UMAP on VAE latent space
# ======================
embedding = umap.UMAP(random_state=42).fit_transform(Z)

plt.figure(figsize=(6, 5))
plt.scatter(embedding[:, 0], embedding[:, 1], c=labels, cmap="tab10", s=40)
plt.title("Easy Task: VAE Latent Space (UMAP)")
plt.xlabel("UMAP-1")
plt.ylabel("UMAP-2")
plt.colorbar(label="Cluster")
plt.tight_layout()
plt.savefig("../results/easy_vae_umap.png")
plt.show()

# ======================
# PCA baseline
# ======================
pca = PCA(n_components=2)
Z_pca = pca.fit_transform(Z)

plt.figure(figsize=(6, 5))
plt.scatter(Z_pca[:, 0], Z_pca[:, 1], c=labels, cmap="tab10", s=40)
plt.title("Easy Task: PCA Baseline")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.tight_layout()
plt.savefig("../results/easy_pca.png")
plt.show()
