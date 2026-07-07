from itertools import combinations
import networkx as nx

def get_persistent_nodes(G_j, G_j1):
    """
    Returns V* = nodes active in both consecutive periods
    
    Parameters:
        G_j  : NetworkX Graph for period j
        G_j1 : NetworkX Graph for period j+1
    
    Returns:
        V_star : set of node ids present in both graphs
    """
    V_star = set(G_j.nodes).intersection(set(G_j1.nodes))   #we prefer set instead of list for faster lookups
    return V_star

def get_restricted_edges(G_j, G_j1, V_star):
    """
    Trims both graphs to only edges between V* nodes
    
    Parameters:
        G_j    : NetworkX Graph for period j
        G_j1   : NetworkX Graph for period j+1
        V_star : set of persistent nodes
    
    Returns:
        E_star_train : set of edges in G_j  within V*  ← training
        E_star_test  : set of edges in G_j1 within V*  ← testing
    """
    E_star_train = set()
    E_star_test  = set()

    for u, v in G_j.edges():
        if u in V_star and v in V_star:
            E_star_train.add((u, v))

    for u, v in G_j1.edges():
        if u in V_star and v in V_star:
            E_star_test.add((u, v))

    return E_star_train, E_star_test

def compute_similarity_scores(G_j_restricted, V_star):
    """
    Computes 5 similarity scores for every pair in V*
    
    Parameters:
        G_j_restricted : G_j trimmed to V* nodes only
        V_star         : set of persistent nodes
    
    Returns:
        dict of 5 similarity score dicts
        {
          'graph_distance'  : {(u,v): score, ...},
          'common_neighbors': {(u,v): score, ...},
          'jaccard'         : {(u,v): score, ...},
          'adamic_adar'     : {(u,v): score, ...},
          'pref_attachment' : {(u,v): score, ...}
        }
    """
    #We compute similarity scores because they are features that describe how likely two unconnected nodes are to form an edge.
    #So there is value in calcuating the similarity scores only for unconnected nodes.

    existing_edges = set(G_j_restricted.edges())
    pairs = [
        (u, v) for u, v in combinations(V_star, 2)
        if (u, v) not in existing_edges
        and (v, u) not in existing_edges
    ]

    # negative distance -> closer leads to higher score
    graph_distance = {}
    pairs_set = set(pairs)

    for u in V_star:
        try:
            lengths = nx.single_source_shortest_path_length(
                        G_j_restricted, u)
            for v, d in lengths.items():
                if (u, v) in pairs_set:
                    graph_distance[(u, v)] = -d
                elif (v, u) in pairs_set:        #undirected graph, important because pairs will be in format (small_id, big_id)
                    graph_distance[(v, u)] = -d
        except nx.NodeNotFound:
            continue

    # fill disconnected pairs
    for u, v in pairs:
        if (u, v) not in graph_distance:
            graph_distance[(u, v)] = float('-inf')

    # count of shared neighbors between u and v        
    common_neighbors = {}
    for u, v in pairs:
        common_neighbors[(u,v)] = len(list(nx.common_neighbors(G_j_restricted, u, v)))

    # common neighbors normalized by total unique neighbors
    jaccard = {
        (u,v): score 
        for u, v, score in nx.jaccard_coefficient(G_j_restricted, pairs)
    }

    
    # common neighbors weighted by rarity of shared neighbor
    adamic_adar = {
        (u,v): score 
        for u, v, score in nx.adamic_adar_index(G_j_restricted, pairs)
    }

    
    # popular nodes attract more connections
    pref_attachment = {
        (u,v): score 
        for u, v, score in nx.preferential_attachment(G_j_restricted, pairs)
    }

    return {
        'graph_distance': graph_distance,
        'common_neighbors': common_neighbors,
        'jaccard': jaccard,
        'adamic_adar': adamic_adar,
        'pref_attachment': pref_attachment
    }



def compute_all_similarities(graphs):
    """
    Loops over all N-1 consecutive graph pairs
    Calls the three functions above for each pair
    
    Parameters:
        graphs : list of N NetworkX Graph objects
                 output of build_graphs()
    
    Returns:
        results : list of N-1 dicts, each containing:
                  {
                    'V_star'      : set of persistent nodes,
                    'E_star_train': set of training edges,
                    'E_star_test' : set of testing edges,
                    'scores'      : similarity score dicts
                  }
    """
    results = []
    for j in range(len(graphs) - 1):
        G_j = graphs[j]
        G_j1 = graphs[j+1]
        
        V_star = get_persistent_nodes(G_j, G_j1)
        E_star_train, E_star_test = get_restricted_edges(G_j, G_j1, V_star)

        G_j_restricted = G_j.subgraph(V_star)

        scores = compute_similarity_scores(G_j_restricted, V_star)

        results.append({
            'period'        : j + 1,
            'V_star'        : V_star,
            'V_star_size'   : len(V_star),          
            'E_star_train'  : E_star_train,
            'E_train_size'  : len(E_star_train),    
            'E_star_test'   : E_star_test,
            'E_test_size'   : len(E_star_test),     
            'scores'        : scores
        })

    return results