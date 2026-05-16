# ============================================================
# CLUSTERING
# ============================================================

from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

import pandas as pd

def scale_data(user_movie_matrix):

    scaler = StandardScaler()

    scaled_data = scaler.fit_transform(user_movie_matrix)

    return scaled_data


def apply_kmeans(scaled_data, k=4):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(scaled_data)

    return kmeans, labels


def evaluate_kmeans(scaled_data):

    inertia = []
    silhouette_scores = []

    K = range(2, 11)

    for k in K:

        kmeans = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = kmeans.fit_predict(scaled_data)

        inertia.append(kmeans.inertia_)

        silhouette_scores.append(
            silhouette_score(scaled_data, labels)
        )

    return K, inertia, silhouette_scores


def apply_pca(scaled_data):

    pca = PCA(n_components=2)

    pca_data = pca.fit_transform(scaled_data)

    return pca_data


def apply_dbscan(scaled_data):

    dbscan = DBSCAN(
        eps=15,
        min_samples=5
    )

    labels = dbscan.fit_predict(scaled_data)

    return labels