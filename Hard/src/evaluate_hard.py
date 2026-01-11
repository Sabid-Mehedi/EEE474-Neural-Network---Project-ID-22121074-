import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    normalized_mutual_info_score
)
from scipy.stats import mode


# =========================
# Load data
# =========================
X = np.load("../results/latent_vectors_hard.npy")
y_true = np.load("../results/labels_hard.npy")


# =========================
# K-Means clustering
# =========================
num_clusters = len(np.unique(y_true))
kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
y_pred = kmeans.fit_predict(X)


# =========================
# Metrics
# =========================
silhouette = silhouette_score(X, y_pred)
ari = adjusted_rand_score(y_true, y_pred)
nmi = normalized_mutual_info_score(y_true, y_pred)


# =========================
# Purity calculation
# =========================
def purity_score(y_true, y_pred):
    clusters = np.unique(y_pred)
    correct = 0

    for cluster in clusters:
        indices = np.where(y_pred == cluster)[0]
        true_labels = y_true[indices]
        most_common = mode(true_labels, keepdims=True)[0][0]
        correct += np.sum(true_labels == most_common)

    return correct / len(y_true)


purity = purity_score(y_true, y_pred)


# =========================
# Print results
# =========================
print("===== HARD TASK EVALUATION RESULTS =====\n")

print(f"Silhouette Score : {silhouette:.4f}")
print(f"ARI              : {ari:.4f}")
print(f"NMI              : {nmi:.4f}")
print(f"Purity           : {purity:.4f}")
