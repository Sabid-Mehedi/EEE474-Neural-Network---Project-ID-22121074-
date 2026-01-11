import numpy as np
import matplotlib.pyplot as plt
import umap
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix

# ======================
# Load data
# ======================
Z = np.load("../results/latent_vectors_hard.npy")
y = np.load("../results/labels_hard.npy")

# ======================
# UMAP visualization
# ======================
embedding = umap.UMAP(random_state=42).fit_transform(Z)

plt.figure(figsize=(6, 5))
plt.scatter(embedding[:, 0], embedding[:, 1], c=y, cmap="tab20", s=40)
plt.title("Hard Task: CVAE Latent Space (Colored by Genre)")
plt.xlabel("UMAP-1")
plt.ylabel("UMAP-2")
plt.colorbar(label="Genre ID")
plt.tight_layout()
plt.savefig("../results/hard_cvae_umap.png")
plt.show()

# ======================
# Cluster vs Genre Heatmap
# ======================
kmeans = KMeans(n_clusters=len(np.unique(y)), random_state=42)
clusters = kmeans.fit_predict(Z)

cm = confusion_matrix(y, clusters)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Hard Task: Cluster vs Genre Distribution")
plt.xlabel("Cluster")
plt.ylabel("Genre")
plt.tight_layout()
plt.savefig("../results/hard_cluster_genre_heatmap.png")
plt.show()
