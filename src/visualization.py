# ============================================================
# VISUALIZATION
# ============================================================

import plotly.express as px

def plot_elbow(K, inertia):

    fig = px.line(
        x=list(K),
        y=inertia,
        markers=True,
        title="Elbow Method"
    )

    fig.show()


def plot_silhouette(K, scores):

    fig = px.line(
        x=list(K),
        y=scores,
        markers=True,
        title="Silhouette Score"
    )

    fig.show()


def plot_clusters(pca_df):

    fig = px.scatter(
        pca_df,
        x='PCA1',
        y='PCA2',
        color='Cluster',
        title='Clusters K-Means'
    )

    fig.show()


def plot_dbscan(pca_df):

    fig = px.scatter(
        pca_df,
        x='PCA1',
        y='PCA2',
        color='DBSCAN_Cluster',
        title='Clusters DBSCAN'
    )

    fig.show()