import numpy as np
import pandas as pd

from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score
from sklearn.preprocessing import LabelEncoder


# =========================
# Load latent vectors
# =========================
X = np.load("../results/latent_vectors_medium.npy")


# =========================
# Load metadata
# =========================
meta = pd.read_csv("../data/JamendoLyrics/JamendoLyrics.csv")
meta = meta.iloc[:len(X)]


# =========================
# Use Genre as ground truth
# =========================
label_col = "Genre"
print(f"Using '{label_col}' as ground-truth labels for ARI.")

label_encoder = LabelEncoder()
y_true = label_encoder.fit_transform(meta[label_col].astype(str))


# =========================
# K-Means
# =========================
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
labels_kmeans = kmeans.fit_predict(X)

sil_kmeans = silhouette_score(X, labels_kmeans)
db_kmeans = davies_bouldin_score(X, labels_kmeans)
ari_kmeans = adjusted_rand_score(y_true, labels_kmeans)


# =========================
# Agglomerative
# =========================
agglo = AgglomerativeClustering(n_clusters=5)
labels_agglo = agglo.fit_predict(X)

sil_agglo = silhouette_score(X, labels_agglo)
db_agglo = davies_bouldin_score(X, labels_agglo)
ari_agglo = adjusted_rand_score(y_true, labels_agglo)


# =========================
# DBSCAN
# =========================
dbscan = DBSCAN(eps=0.8, min_samples=5)
labels_dbscan = dbscan.fit_predict(X)

mask = labels_dbscan != -1

if len(set(labels_dbscan[mask])) > 1:
    sil_dbscan = silhouette_score(X[mask], labels_dbscan[mask])
    db_dbscan = davies_bouldin_score(X[mask], labels_dbscan[mask])
    ari_dbscan = adjusted_rand_score(y_true[mask], labels_dbscan[mask])
else:
    sil_dbscan = float("nan")
    db_dbscan = float("nan")
    ari_dbscan = float("nan")


# =========================
# Print results
# =========================
print("\n===== MEDIUM TASK CLUSTERING RESULTS =====\n")

print("K-Means")
print(f"Silhouette Score : {sil_kmeans:.4f}")
print(f"Davies-Bouldin   : {db_kmeans:.4f}")
print(f"ARI              : {ari_kmeans:.4f}\n")

print("Agglomerative")
print(f"Silhouette Score : {sil_agglo:.4f}")
print(f"Davies-Bouldin   : {db_agglo:.4f}")
print(f"ARI              : {ari_agglo:.4f}\n")

print("DBSCAN")
print(f"Silhouette Score : {sil_dbscan}")
print(f"Davies-Bouldin   : {db_dbscan}")
print(f"ARI              : {ari_dbscan}")
