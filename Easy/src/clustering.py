import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from sklearn.preprocessing import StandardScaler

from dataset import load_dataset


# ==========================
# Load raw MFCC features
# ==========================
DATA_PATH = "../data/MIR-1K/UndividedWavfile"
X_raw, _ = load_dataset(DATA_PATH)

scaler = StandardScaler()
X_raw = scaler.fit_transform(X_raw)


# ==========================
# Load VAE latent vectors
# ==========================
latent_vectors = np.load("../results/latent_vectors.npy")


NUM_CLUSTERS = 5


# ==========================
# VAE + KMeans
# ==========================
kmeans_vae = KMeans(n_clusters=NUM_CLUSTERS, random_state=42, n_init=10)
labels_vae = kmeans_vae.fit_predict(latent_vectors)

sil_vae = silhouette_score(latent_vectors, labels_vae)
ch_vae = calinski_harabasz_score(latent_vectors, labels_vae)


# ==========================
# PCA + KMeans (Baseline)
# ==========================
pca = PCA(n_components=8)
X_pca = pca.fit_transform(X_raw)

kmeans_pca = KMeans(n_clusters=NUM_CLUSTERS, random_state=42, n_init=10)
labels_pca = kmeans_pca.fit_predict(X_pca)

sil_pca = silhouette_score(X_pca, labels_pca)
ch_pca = calinski_harabasz_score(X_pca, labels_pca)


# ==========================
# Print results
# ==========================
print("===== EASY TASK CLUSTERING RESULTS =====\n")

print("VAE + KMeans")
print(f"Silhouette Score        : {sil_vae:.4f}")
print(f"Calinski-Harabasz Index : {ch_vae:.2f}\n")

print("PCA + KMeans (Baseline)")
print(f"Silhouette Score        : {sil_pca:.4f}")
print(f"Calinski-Harabasz Index : {ch_pca:.2f}")
