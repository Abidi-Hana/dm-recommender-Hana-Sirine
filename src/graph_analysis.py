# ============================================================
# GRAPH ANALYSIS
# ============================================================

import networkx as nx
import community as community_louvain

from collections import Counter

def create_graph(df):

    G = nx.Graph()

    filtered_df = df[df['rating'] >= 3.5]

    for _, row in filtered_df.iterrows():

        user = f"user_{row['userId']}"
        movie = row['title']

        G.add_node(user, bipartite=0)
        G.add_node(movie, bipartite=1)

        G.add_edge(
            user,
            movie,
            weight=row['rating']
        )

    return G


def degree_centrality_analysis(G):

    degree = nx.degree_centrality(G)

    return degree


def betweenness_analysis(G):

    betweenness = nx.betweenness_centrality(
        G,
        k=100
    )

    return betweenness


def pagerank_analysis(G):

    pagerank = nx.pagerank(G)

    return pagerank


def louvain_communities(G):

    partition = community_louvain.best_partition(G)

    return partition