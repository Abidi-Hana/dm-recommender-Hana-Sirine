# ============================================================
# RECOMMENDATION SYSTEM
# ============================================================

from sklearn.metrics.pairwise import cosine_similarity

import pandas as pd

def recommend_movies(
    user_id,
    user_movie_matrix,
    df,
    top_n=10
):

    cluster = user_movie_matrix.loc[user_id, 'cluster']

    users_cluster = user_movie_matrix[
        user_movie_matrix['cluster'] == cluster
    ].index

    cluster_data = df[
        df['userId'].isin(users_cluster)
    ]

    watched_movies = df[
        df['userId'] == user_id
    ]['title'].tolist()

    recommendations = (
        cluster_data.groupby('title')['rating']
        .mean()
        .sort_values(ascending=False)
    )

    recommendations = recommendations[
        ~recommendations.index.isin(watched_movies)
    ]

    return recommendations.head(top_n)


def movie_similarity(user_movie_matrix):

    similarity = cosine_similarity(
        user_movie_matrix.drop(
            'cluster',
            axis=1
        ).T
    )

    similarity_df = pd.DataFrame(
        similarity,
        index=user_movie_matrix.columns[:-1],
        columns=user_movie_matrix.columns[:-1]
    )

    return similarity_df


def similar_movies(
    movie_name,
    similarity_df,
    top_n=10
):

    scores = similarity_df[movie_name]

    scores = scores.sort_values(
        ascending=False
    )

    return scores.iloc[1:top_n+1]