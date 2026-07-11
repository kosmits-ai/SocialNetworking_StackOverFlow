import networkx as nx
import igraph as ig
import random
import time
from multiprocessing import Pool


def _safe_katz_alpha(G, default_alpha=0.005, safety_margin=0.9):
    """
    Katz centrality's power iteration only converges for alpha < 1/lambda_max
    of the adjacency matrix. A fixed alpha=0.005 works for some periods and
    silently falls back to all-zeros for others depending on how hub-heavy
    that period's graph is. 
    """
    try:
        import scipy.sparse.linalg as sla
        try:
            A = nx.to_scipy_sparse_array(G, dtype=float) #converts graph to matrix
        except AttributeError:
            A = nx.to_scipy_sparse_matrix(G, dtype=float)  # older networkx
        eigval = sla.eigs(A, k=1, which='LR', return_eigenvectors=False, maxiter=2000) #give the biggest value of lambda_max
        lambda_max = abs(eigval[0].real)
        if lambda_max <= 0:
            return default_alpha
        return safety_margin / lambda_max #to ensure alpha < 1/lamba_max we do alpa = 0.9/lambda_max
    except Exception:
        return default_alpha


def calculate_centrality_metrics(args, k_sample=1000, seed=42):
    """
    Computes all 5 centrality measures for a single graph G.

    1) Degree centrality, the easiest metric computed directly through NetworkX.

    2) Closeness and betweenness centralities computed through igraph's C implementation (faster computation).
       Both are computed on a k_sample of source nodes.

    3) We prefer sampling instead of cutoff because cutoff did not lead to faster computations (already all nodes reach the others with little hops).

    4) Eigenvector centrality computed directly through NetworkX (not computational heavy proccess)

    5) For Katz centrality, we use nx.katz_centrality, with alpha chosen from the period's own
       largest eigenvalue instead of one fixed guess.

    Parameters:
        args     : tuple of (period_index, G)
        k_sample : number of source nodes sampled for closeness/betweenness
        seed     : RNG seed for reproducibility

    Returns:
        tuple of (period_index, dict of centrality results)
    """
    i, G = args
    n = G.number_of_nodes()
    k = min(k_sample, n)

    print(f"\nPeriod {i+1}: {n} nodes, {G.number_of_edges()} edges "
          f"(sampling k={k} source nodes for closeness/betweenness)")

    t = time.time()
    degree = nx.degree_centrality(G)    #how many edges each node forms with its neighbors,  degree = (total neighbors) / (all nodes -1)
    print(f"  Degree:      {time.time()-t:.1f}s")

    # convert NetworkX -> igraph once, reuse for closeness + betweenness
    G_ig = ig.Graph.from_networkx(G)
    nodes = G_ig.vs['_nx_name']

    rng = random.Random(seed)
    sample_idx = rng.sample(range(n), k) if k < n else list(range(n)) #sampling k nodes if total_nodes > k

    t = time.time()
    # igraph's closeness is reachable/sum_of_distances - normalized within
    # each node's own connected component, not against the whole graph.
    # That means a node stuck in a tiny isolated pair scores a "perfect" 1.0.

    #when igraph closeness process computes closeness for node v, it only sums distances from nodes that v can reach.
    closeness_raw = G_ig.closeness(vertices=sample_idx)
    
    comp = G_ig.connected_components(mode='weak') # create islands of connections
    membership = comp.membership # in which of those islands each node exists
    comp_sizes = comp.sizes() #how big is each island
    closeness = {}
    for j, idx in enumerate(sample_idx):
        raw = closeness_raw[j]
        if raw is None:
            closeness[nodes[idx]] = 0.0
            continue
        reachable = comp_sizes[membership[idx]] - 1
        closeness[nodes[idx]] = raw * (reachable / (n - 1)) if n > 1 else 0.0 #multiply by (reachable/(n-1)) to penalize small components relative to the whole graph.
    print(f"  Closeness:   {time.time()-t:.1f}s  (sampled {k}/{n} nodes)")

    t = time.time()
    norm_factor = (n - 1) * (n - 2) / 2 if n > 2 else 1 #total count of node-pairs except of one element.
    betweenness_raw = G_ig.betweenness(sources=sample_idx, targets=None) #sample k starting nodes
    rescale = n / k  # revert the k-sampling out of n nodes by multiplying with n/k
    betweenness = {
        nodes[j]: (betweenness_raw[j] * rescale) / norm_factor
        for j in range(n)
    }
    print(f"  Betweenness: {time.time()-t:.1f}s  (sampled k={k} pivots)")

    t = time.time()
    try:
        eigenvector = nx.eigenvector_centrality(G, max_iter=1000) #importance come from being connected with important nodes.
    except nx.PowerIterationFailedConvergence:
        eigenvector = {node: 0.0 for node in G.nodes()}
    print(f"  Eigenvector: {time.time()-t:.1f}s")

    t = time.time()
    alpha = _safe_katz_alpha(G)
    try:
        katz = nx.katz_centrality(G, alpha=alpha, max_iter=1000) #use alpha computed for each period
    except Exception:
        katz = {node: 0.0 for node in G.nodes()}
    print(f"  Katz:        {time.time()-t:.1f}s  (alpha={alpha:.6f})")

    return (i, {
        'degree'      : degree,
        'closeness'   : closeness,
        'betweenness' : betweenness,
        'eigenvector' : eigenvector,
        'katz'        : katz
    })


def calculate_all_centralities(graphs, k_sample=1000, seed=42):
    """
    Computes all 5 centrality measures for every graph in the list of
    temporal subgraphs, in parallel across periods.
    """
    args = [(i, G) for i, G in enumerate(graphs)]

    with Pool(processes=min(5, len(graphs))) as pool:
        results = pool.starmap(
            calculate_centrality_metrics,
            [(a, k_sample, seed) for a in args]
        )

    results.sort(key=lambda x: x[0])
    all_centralities = [centralities for _, centralities in results]

    return all_centralities