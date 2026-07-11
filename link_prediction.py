"""
PART III STARTER TEMPLATE
=========================

"""

import pickle
import gzip
import math


# ---------------------------------------------------------------------
# STEP 1 - Load Part II's output
# ---------------------------------------------------------------------

def load_similarity_results(path='results/part2_similarity_results.pkl.gz'):
    """
    Loads the pickled Part II output. Handles both gzip and plain pickle  based on the file extension.
    """
    opener = gzip.open if path.endswith('.gz') else open
    with opener(path, 'rb') as f:
        data = pickle.load(f)

    print(f"Loaded {len(data['similarity_results'])} period pairs "
          f"(N={data['N']}, negative_ratio={data['NEGATIVE_RATIO']}, "
          f"seed={data['seed']})")
    return data


# ---------------------------------------------------------------------
# STEP 2 - What's inside each period-pair result 
# ---------------------------------------------------------------------
#
# similarity_results is a list of N-1 dicts. Each dict has:
#
#   'period'            : period-pair index (1-based)
#   'V_star'             : set of persistent node ids
#   'V_star_size'         : |V*|
#   'E_star_train'        : set of (u,v) edges realized at T_j        <- ground truth for Eq. 20 (training)
#   'E_train_size'        : |E*_train|
#   'E_star_test'         : set of (u,v) edges realized at T_j+1      <- ground truth for Q3 (testing)
#   'E_test_size'         : |E*_test|
#   'n_possible_pairs'    : |V*|*(|V*|-1)/2  <- the TRUE |E0|. Use this
#                            for lambda (Eq. 17)
#   'is_train_positive'   : dict {(u,v): bool}  -> ground truth E for Eq. 20
#   'is_test_positive'    : dict {(u,v): bool}  -> ground truth E for Q3
#   'scores'              : dict of 5 dicts, one per similarity measure:

#         scores['graph_distance']   -> {(u,v): -distance, or -inf if unreachable}
#         scores['common_neighbors'] -> {(u,v): count}
#         scores['jaccard']          -> {(u,v): ratio in [0,1]}
#         scores['adamic_adar']      -> {(u,v): score}
#         scores['pref_attachment']  -> {(u,v): score}
#
# Every dict above is keyed by the SAME set of (u,v) pairs: all of
# E_star_train, all of E_star_test, plus the sampled negatives.


# ---------------------------------------------------------------------
# STEP 3 - Gotcha #1: filter -inf before touching graph_distance
# ---------------------------------------------------------------------

def clean_graph_distance(gd_scores):
    """
    graph_distance scores are -inf for pairs that are unreachable in
    that period's graph. 
    
    !!!!!! Histogramming, sorting, or interval math on raw -inf values
            will break or silently distort results.  !!!!!!!!!!!

    This only applies to 'graph_distance' - the other 4 metrics
    (common_neighbors, jaccard, adamic_adar, pref_attachment) are
    always finite by construction and need no special handling.

    Returns:
        finite   : dict {(u,v): score} with -inf pairs removed
        unreachable_pairs : set of (u,v) that were -inf (decide separately
                             how to score these - e.g. always "not an edge")
    """
    finite = {}
    unreachable_pairs = set()
    for pair, score in gd_scores.items():
        if math.isinf(score):
            unreachable_pairs.add(pair)
        else:
            finite[pair] = score
    return finite, unreachable_pairs


def compute_lambda(true_positive_count, n_possible_pairs):
    """
    Eq. 17: lambda = |E| / |E0|

    Both numbers here must be un-sampled counts:
      - true_positive_count : len(E_star_train) or len(E_star_test),
                               whichever ground truth you're scoring
                               against right now.

      - n_possible_pairs     : the 'n_possible_pairs' field above
                               (|V*|*(|V*|-1)/2).

    Don't substitute len(candidate_pairs_scored) for either argument,
    that number reflects how many negatives were sampled, not a real
    quantity in the formula.
    """
    return true_positive_count / n_possible_pairs


# ---------------------------------------------------------------------
# STEP 5 - Where your own work plugs in (TODO)
# ---------------------------------------------------------------------

def find_optimal_range(scores, ground_truth_positive, n_possible_pairs):
    """
    TODO (Part III, Q1 / Eq. 20): search over candidate R_X range-sets
    (Eq. 18 or 19) to maximize ACC(R_X, E) as defined by Eq. 14-16.

    SUPER SOS:
      - TPR (Eq. 15) and TNR (Eq. 16) can both be computed directly on
        the scored sample (positives + sampled negatives) - TPR is
        exact since all positives are kept; TNR is a rate, so the
        rate measured on the sample is a valid estimate of the rate
        in the full population, no rescaling needed there.
      - lambda (Eq. 17) is the one exception - use compute_lambda()
        above with the true counts, not the sampled pool size.

    Parameters:
        scores                 : one of the 5 scores dicts, e.g.
                                  result['scores']['jaccard']
                                  (already cleaned of -inf if this is
                                  graph_distance - see clean_graph_distance)
        ground_truth_positive   : result['is_train_positive'] for Eq. 20
        n_possible_pairs        : result['n_possible_pairs']

    Returns:
        R_X_star : whatever representation you choose for the optimal
                   range-set (e.g. list of (low, high) tuples)
    """
    raise NotImplementedError("Implement the Eq. 20 search here")


def evaluate_accuracy(scores, R_X, ground_truth_positive, n_possible_pairs):
    """
    TODO: apply a fixed R_X to the given ground truth and return
    ACC(R_X, E) via Eq. 14-17. Reused for both training accuracy
    (Q2, ground_truth_positive = is_train_positive) and testing
    accuracy (Q3, ground_truth_positive = is_test_positive, but
    R_X must be the SAME R_X_star found on training - do not
    re-optimize on the test set).
    """
    raise NotImplementedError("Implement Eq. 14-16 here")


# ---------------------------------------------------------------------
# STEP 6 - Putting it together (skeleton)
# ---------------------------------------------------------------------

if __name__ == "__main__":
    data = load_similarity_results()
    similarity_results = data['similarity_results']

    measure_names = ['graph_distance', 'common_neighbors', 'jaccard',
                      'adamic_adar', 'pref_attachment']

    for result in similarity_results:
        print(f"\nPeriod pair {result['period']}: "
              f"|V*|={result['V_star_size']:,}, "
              f"|E_train|={result['E_train_size']:,}, "
              f"|E_test|={result['E_test_size']:,}")

        for measure in measure_names:
            scores = result['scores'][measure]

            # Gotcha #1 - only graph_distance needs this
            if measure == 'graph_distance':
                scores, unreachable = clean_graph_distance(scores)

            # --- TODO: call your find_optimal_range() / evaluate_accuracy() ---
            # R_X_star = find_optimal_range(
            #     scores, result['is_train_positive'], result['n_possible_pairs'])
            # train_acc = evaluate_accuracy(
            #     scores, R_X_star, result['is_train_positive'], result['n_possible_pairs'])
            # test_acc = evaluate_accuracy(
            #     scores, R_X_star, result['is_test_positive'], result['n_possible_pairs'])
            # print(f"  {measure:16s} train_acc={train_acc:.4f}  test_acc={test_acc:.4f}")
            pass