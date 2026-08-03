import networkx as nx
import random


def get_persistent_nodes(G_j, G_j1):
    """
    Returns V* = nodes active in both consecutive periods

    Parameters:
        G_j  : NetworkX Graph for period j
        G_j1 : NetworkX Graph for period j+1

    Returns:
        V_star : set of node ids present in both graphs (intersection of G_j and G_j1)
    """
    return set(G_j.nodes) & set(G_j1.nodes)


def get_restricted_edges(G_j, G_j1, V_star):
    """
    Trims both graphs to only edges between V* nodes

    Parameters:
        G_j    : NetworkX Graph for period j
        G_j1   : NetworkX Graph for period j+1
        V_star : set of persistent nodes

    Returns:
        E_star_train : set of edges in G_j  within V*  <- training
        E_star_test  : set of edges in G_j1 within V*  <- testing
    """
    E_star_train = {(min(u, v), max(u, v)) for u, v in G_j.edges()
                     if u in V_star and v in V_star}
    E_star_test = {(min(u, v), max(u, v)) for u, v in G_j1.edges()
                    if u in V_star and v in V_star}
    return E_star_train, E_star_test


def _distances_for_fixed_pairs(G, pairs):
    """
    Computes exact shortest-path distances for a fixed set of pairs
    (E_star_train, E_star_test edges -> every one of them must be scored, since Part III needs ground truth for all of them).

    Returns:
        dict {(u, v): -distance}; unreachable pairs get float('-inf')
    """
    graph_distance = {}
    for u, v in pairs:
        try:
            d = nx.shortest_path_length(G, source=u, target=v)
            graph_distance[(u, v)] = -d
        except nx.NetworkXNoPath:
            graph_distance[(u, v)] = float('-inf')
    return graph_distance


def _sample_negatives_with_distances(G, V_star, existing_edges, n_negative_samples,
                                      n_sources=None, seed=42):
    """
    Samples n_negative_samples non-edge pairs together with their exact
    graph distance.

    We calculate for a sampled set of nodes (anchors) all the distances for their reachable nodes
    and then we keep a random sample of those.

    Parameters:
        G                  : G_j restricted to V*
        V_star             : set of persistent nodes
        existing_edges     : set of (u,v) pairs to exclude (already edges)
        n_negative_samples : how many negative pairs to produce
        n_sources          : number of anchor nodes to use (auto-scaled to
                              the requested sample size if not given)
        seed                : RNG seed

    Returns:
        negatives      : set of (u, v) negative pairs
        graph_distance : dict {(u, v): -distance} for those pairs
    """
    rng = random.Random(seed)
    V_list = sorted(V_star)
    nV = len(V_list)

    if n_sources is None:
        # sample random nodes for distance calculation of every node they can reach.
        n_sources = min(300, nV)

    remaining_pool = V_list[:]
    rng.shuffle(remaining_pool)
    per_anchor_target = n_negative_samples // max(n_sources, 1) + 1 #how many samples we will keep from each anchor

    negatives = set()
    graph_distance = {}
    used_anchors = 0

    # We calculate for a sampled set of nodes (anchors) all the distances for their reachable nodes and then we keep a random sample of those.
    # Even though searching for the reachable distances is the expensive part, sampling and keeping some of them reduces the computational costs later. 
    while len(negatives) < n_negative_samples and remaining_pool and used_anchors < n_sources:
        a = remaining_pool.pop()
        used_anchors += 1
        if len(negatives) >= n_negative_samples:
            break
        lengths = nx.single_source_shortest_path_length(G, a)
        reachable = [v for v in lengths if v != a and v in V_star]
        rng.shuffle(reachable)

        picked = 0
        for v in reachable:
            if picked >= per_anchor_target or len(negatives) >= n_negative_samples:
                break
            pair = (min(a, v), max(a, v))
            if pair in existing_edges or pair in negatives:
                continue
            negatives.add(pair)
            graph_distance[pair] = -lengths[v]
            picked += 1

    return negatives, graph_distance

def _sample_uniform_negatives(V_list, existing_edges, n_target, seed=42):
    """
    Draws n_target non-edge pairs uniformly at random from V* x V*.
 
    Unlike the anchor-BFS harvester above, this samples pairs without any
    reachability constraint, so unreachable pairs can be
    drawn just like any other. That is exactly what makes the resulting
    negatives a representative sample of the true non-edge population
 
     compute distances via _distances_for_fixed_pairs in get_candidate_pairs
 
    Parameters:
        V_list         : list of persistent nodes (V*)
        existing_edges : set of (u,v) pairs to reject (positives + any
                         negatives already chosen)
        n_target       : how many uniform negatives to return
        seed           : RNG seed
 
    Returns:
        negatives : set of (u, v) uniformly-sampled non-edge pairs, u < v
    """
    rng = random.Random(seed)
    V_list = sorted(V_list)          # stable order -> reproducible draws
    nV = len(V_list)
 
    negatives = set()
    if nV < 2 or n_target <= 0:
        return negatives
 
   
    while len(negatives) < n_target:
        u = V_list[rng.randrange(nV)]
        v = V_list[rng.randrange(nV)]
        if u == v:
            continue
        pair = (min(u, v), max(u, v))
        if pair in existing_edges or pair in negatives:
            continue
        negatives.add(pair)
 
    return negatives
 
 
def get_candidate_pairs(G, V_star, E_star_train, E_star_test,
                         negative_ratio=5, n_negative_samples=None, seed=42,
                         uniform_fraction=0.3, max_uniform_exact=10000):
    """
    Builds a candidate pool via negative sampling, instead of
    enumerating combinations(V_star, 2) - O(|V*|^2), billions to trillions
    of pairs at this dataset's scale.
 
    Also computes graph_distance for every candidate along the way,
    exploiting three facts to avoid the full BFS from every 
    node cost:
      - E_star_train pairs are, by construction, edges in G already ->
        their distance is trivially 1, no search needed.
      - E_star_test pairs (which may not exist in G yet - that's the
        point of link prediction) are a fixed set.
      - Negative pairs are something we get to choose, so we generate
        them via a small number of anchor-node BFS runs and harvest many
        negatives (with exact distances) per anchor (see _sample_negatives_with_distances),
        instead of a fresh bidirectional search per negative pair.
 
    hop-distance cutoff did not work as nearly every pair in
    the component is already within 3-4 hops of each other
    regardless of graph size and  a cutoff barely reduces the candidate.
 
    Parameters:
        G                   : G_j restricted to V*
        V_star              : set of persistent nodes
        E_star_train        : ground-truth positive edges for Tj
        E_star_test         : ground-truth positive edges for Tj+1
        negative_ratio      : sampled negatives per positive edge (used
                               when n_negative_samples is None)
        n_negative_samples  : absolute number of negative pairs to sample;
                               overrides negative_ratio if given
        uniform_fraction    : share of the negative budget drawn uniformly at
                               random from V* x V* (representative, with exact
                               distances) instead of via anchor BFS
        max_uniform_exact   : hard cap on the uniform slice, since each uniform
                               pair costs one exact shortest-path search
        seed                : RNG seed
 
    Returns:
        pairs             : set of candidate (u, v) pairs (all positives +
                             sampled negatives), u < v
        is_positive       : dict {(u, v): bool} - True if the pair is an
                             actual edge in EITHER E_star_train or
                             E_star_test. Handy for "is this a real edge
                             at all" checks, but NOT sufficient on its own
                             for Part III - see the two dicts below.
        is_train_positive : dict {(u, v): bool} - True if the pair is in
                             E_star_train specifically. This is the
                             ground truth E to use for Eq. 20's TRAINING
                             accuracy (ACC(R_X, E_star_train)).
        is_test_positive  : dict {(u, v): bool} - True if the pair is in
                             E_star_test specifically. This is the ground
                             truth E to use for question 3's TESTING
                             accuracy (ACC(R_X, E_star_test)). A pair can
                             be train-positive, test-positive, both
                             (edge persisted across periods), or neither
                             (a sampled negative) - check the specific
                             dict for whichever accuracy you're computing,
                             not is_positive.
        graph_distance    : dict {(u, v): -distance} for every pair in
                             `pairs` (computed here, not recomputed later)
        n_possible_pairs  : |V*|*(|V*|-1)/2, the true |E0| - needed to
                             correctly rescale Eq. 16's TNR term in Part
                             III, since only a sample of true negatives
                             was actually scored, not all of them
    """
    V_list = list(V_star)
    nV = len(V_list)
 
    train_set = {(min(u, v), max(u, v)) for u, v in E_star_train}
    test_set = {(min(u, v), max(u, v)) for u, v in E_star_test}
    positives = train_set | test_set #(edges that exist in t = j) OR (edges that exist in t = j + 1)
 
    if n_negative_samples is None:
        n_negative_samples = negative_ratio * max(len(positives), 1)    #negative ratio * length(all existed edges in t_j and t_j+1)
    n_possible_pairs = nV * (nV - 1) // 2
    n_negative_samples = min(n_negative_samples, max(n_possible_pairs - len(positives), 0))
 
    graph_distance = {}
 
    # 1. training-edges are already edges in G
 
    for pair in train_set:
        graph_distance[pair] = -1
 
    # 2. test-only-edges are those that occured in t = j + 1 and not in t = j
    test_only = test_set - train_set
    graph_distance.update(_distances_for_fixed_pairs(G, test_only))
 
    # 3. negative pairs. The anchor-BFS sampling is cheap but only samples
    #    reachable pairs, all coming from  ~300 anchor nodes, so
    #    it is not a uniform sample of non-edges. To restore representativeness we first draw a
    #    bounded slice uniformly at random from V* x V* and score its exact
    #    graph distance (-inf when unreachable), then let the cheap harvester
    #    fill the remaining list.
    #
    #    each uniform pair costs one exact shortest-path search
    n_uniform = min(int(uniform_fraction * n_negative_samples), max_uniform_exact)
    uniform_negatives = _sample_uniform_negatives(
        V_list, positives, n_uniform, seed=seed
    )
    graph_distance.update(_distances_for_fixed_pairs(G, uniform_negatives))
 
    n_anchor = max(n_negative_samples - len(uniform_negatives), 0)
    existing_edges = positives | uniform_negatives
    anchor_negatives, neg_distances = _sample_negatives_with_distances(
        G, V_star, existing_edges, n_anchor, seed=seed
    )
    graph_distance.update(neg_distances)
 
    negatives = uniform_negatives | anchor_negatives
 
    pairs = positives | negatives
    is_positive = {p: (p in positives) for p in pairs}
    # Separate train/test flags
    # accuracy needs ground truth E=E_star_train specifically, and
    # question 3's testing accuracy needs E=E_star_test specifically. 
    is_train_positive = {p: (p in train_set) for p in pairs}
    is_test_positive = {p: (p in test_set) for p in pairs}
 
    return pairs, is_positive, is_train_positive, is_test_positive, graph_distance, n_possible_pairs
    
 
 
def compute_similarity_scores(G_j_restricted, pairs, graph_distance):
    """
    Computes 5 similarity scores for the given (bounded) candidate pairs.
 
    Parameters:
        G_j_restricted : G_j trimmed to V* nodes only
        pairs          : candidate (u, v) pairs, from get_candidate_pairs()
        graph_distance : precomputed {(u, v): -distance}, from
                         get_candidate_pairs()
 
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
    pairs = list(pairs)
 
    common_neighbors = {
        (u, v): len(list(nx.common_neighbors(G_j_restricted, u, v)))
        for u, v in pairs
    }
 
    jaccard = {
        (u, v): score
        for u, v, score in nx.jaccard_coefficient(G_j_restricted, pairs)
    }
 
    adamic_adar = {
        (u, v): score
        for u, v, score in nx.adamic_adar_index(G_j_restricted, pairs)
    }
 
    pref_attachment = {
        (u, v): score
        for u, v, score in nx.preferential_attachment(G_j_restricted, pairs)
    }
 
    return {
        'graph_distance': graph_distance,
        'common_neighbors': common_neighbors,
        'jaccard': jaccard,
        'adamic_adar': adamic_adar,
        'pref_attachment': pref_attachment
    }
 
 
def compute_all_similarities(graphs, negative_ratio=5, n_negative_samples=None, seed=42):
    """
    Loops over all N-1 consecutive graph pairs. Computes persistent nodes,
    edge sets, and similarity scores for each.
 
    Parameters:
        graphs             : list of N NetworkX Graph objects
                              (build_graphs output)
        negative_ratio     : sampled negative pairs per edge
        n_negative_samples : absolute negative-sample count (overrides
                              negative_ratio if given)
        seed               : RNG seed
 
    Returns:
        results : list of N-1 dicts, each containing:
                  {
                    'period'          : period pair index,
                    'V_star'          : set of persistent nodes,
                    'V_star_size'     : |V*|,
                    'E_star_train'    : set of training edges,
                    'E_train_size'    : |E*_train|,
                    'E_star_test'     : set of testing edges,
                    'E_test_size'     : |E*_test|,
                    'n_possible_pairs': |V*|*(|V*|-1)/2 - the true |E0|,
                                        needed for Part III's Eq. 16/17
                                        since only a sample of true
                                        negatives was actually scored,
                    'is_positive'     : dict {(u,v): bool} - True if the
                                        pair is a real edge in either
                                        period.
                    'is_train_positive': dict {(u,v): bool} - True if the
                                        pair is in E_star_train. This will be used
                                        as ground truth E for Eq. 20's
                                        training accuracy.
                    'is_test_positive': dict {(u,v): bool} - True if the
                                        pair is in E_star_test. This will be used
                                        as ground truth E for question 3's
                                        testing accuracy.
                    'scores'          : similarity score dicts
                  }
    """
    results = []
    for j in range(len(graphs) - 1):
        G_j = graphs[j]
        G_j1 = graphs[j + 1]
 
        V_star = get_persistent_nodes(G_j, G_j1)
        E_star_train, E_star_test = get_restricted_edges(G_j, G_j1, V_star)
 
        
        G_j_restricted = G_j.subgraph(V_star).copy()
 
        (pairs, is_positive, is_train_positive, is_test_positive,
         graph_distance, n_possible_pairs) = get_candidate_pairs(
            G_j_restricted, V_star, E_star_train, E_star_test,
            negative_ratio=negative_ratio,
            n_negative_samples=n_negative_samples, seed=seed
        )
 
        scores = compute_similarity_scores(G_j_restricted, pairs, graph_distance)
 
        results.append({
            'period'            : j + 1,
            'V_star'            : V_star,
            'V_star_size'       : len(V_star),
            'E_star_train'      : E_star_train,
            'E_train_size'      : len(E_star_train),
            'E_star_test'       : E_star_test,
            'E_test_size'       : len(E_star_test),
            'n_possible_pairs'  : n_possible_pairs,
            'is_positive'       : is_positive,
            'is_train_positive' : is_train_positive,
            'is_test_positive'  : is_test_positive,
            'scores'            : scores
        })
 
    return results
 
def print_similarity_summary(similarity_results, dates=None):
    """
    Prints an overview table, one row per period pair: V* size,
    train/test edge counts, how many pairs were actually scored, the true
    |E0| they were sampled from, and the reduction factor.
 
    Parameters:
        similarity_results : output of compute_all_similarities()
        dates               : optional list of N+1 readable date strings
                              (from get_readable_dates) - if given, each
                              row is annotated with its date range
    """
    print("\n" + "=" * 88)
    print("PART II SUMMARY - overview across all period pairs")
    print("=" * 88)
    header = (f"{'Period':>6} | {'V*':>9} | {'E_train':>9} | {'E_test':>9} | "
              f"{'scored':>10} | {'true |E0|':>14} | {'reduction':>10}")
    print(header)
    print("-" * len(header))
    for r in similarity_results:
        n_scored = len(r['scores']['jaccard'])
        reduction = r['n_possible_pairs'] / n_scored if n_scored else float('inf')
        date_note = ""
        if dates is not None:
            j = r['period'] - 1
            if j + 1 < len(dates):
                date_note = f"  ({dates[j]} -> {dates[j+1]})"
        print(f"{r['period']:>6} | {r['V_star_size']:>9,} | {r['E_train_size']:>9,} | "
              f"{r['E_test_size']:>9,} | {n_scored:>10,} | {r['n_possible_pairs']:>14,} | "
              f"{reduction:>9.0f}x{date_note}")
    print("=" * 88 + "\n")
 