import networkx as nx
from multiprocessing import Pool
import os

# multiprocessing requires the function to accept a single tuple argument
# we unpack (i, G) inside the function
def calculate_centrality_metrics(args):
    """
    Computes all 5 centrality measures for a single graph G.

    Parameters:
        args : tuple of (period_index, G)
               G is a NetworkX Graph object

    Returns:
        tuple of (period_index, dict of centrality results)
        each value is itself a dict {node_id: centrality_score}
    """
    i, G = args  # unpack tuple for multiprocessing compatibility

    #How many direct connections per node
    degree = nx.degree_centrality(G)

    #On average how many hops does a node need to reach every other node
    closeness = nx.closeness_centrality(G)

    #how many shortest paths between other nodes pass through this node
    #if graph has more than 1000 nodes, use a sample of 1000
    betweenness = nx.betweenness_centrality(G, k=min(1000, len(G.nodes())))

    #calcuates the importance of neighbor connections
    try:
        eigenvector = nx.eigenvector_centrality(G, max_iter=1000)
    except nx.PowerIterationFailedConvergence:
        # assign 0 to all nodes if it fails to converge
        eigenvector = {node: 0.0 for node in G.nodes()}
    
    #extension of eigenvector. It doesn't use only direct connections, it calculates also the connections that require more hops but weights them down.
    # alpha < 1 / max(eigenvalue)
    try:
        katz = nx.katz_centrality(G, alpha=0.005)
    except Exception:
        katz = {node: 0.0 for node in G.nodes()}

    return (i, {
        'degree'      : degree,
        'closeness'   : closeness,
        'betweenness' : betweenness,
        'eigenvector' : eigenvector,
        'katz'        : katz
    })


def calculate_all_centralities(graphs):
    """
    Computes all 5 centrality measures for every graph
    in the list of temporal subgraphs.
    Uses multiprocessing to run all periods in parallel.

    Parameters:
        graphs : list of N NetworkX Graph objects
                 output of build_graphs()

    Returns:
        all_centralities : list of N dicts,
                           each dict is output of calculate_centrality_metrics()
    """
    # pair each graph with its index for multiprocessing
    args = [(i, G) for i, G in enumerate(graphs)]

    # run all periods in parallel using all available CPU cores
    with Pool(processes=os.cpu_count()) as pool:
        results = pool.map(calculate_centrality_metrics, args)

    # results may return out of order - sort by period index
    results.sort(key=lambda x: x[0])

    # strip index, keep only centrality dicts
    all_centralities = [centralities for _, centralities in results]

    return all_centralities