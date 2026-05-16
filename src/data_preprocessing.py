# ============================================================
# DATA PREPROCESSING
# ============================================================

import pandas as pd

def load_data():

    ratings = pd.read_csv("data/ratings.csv")
    movies = pd.read_csv("data/movies.csv")

    return ratings, movies


def merge_data(ratings, movies):

    df = pd.merge(ratings, movies, on='movieId')

    return df


def clean_data(df):

    df.drop_duplicates(inplace=True)

    return df


def create_user_movie_matrix(df):

    matrix = df.pivot_table(
        index='userId',
        columns='title',
        values='rating'
    ).fillna(0)

    return matrix