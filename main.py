import os
import pickle
from src.loader        import load_and_split_data, get_readable_dates
from src.graph_builder import build_graphs, get_graphs_info
from src.centrality    import calculate_all_centralities
from src.visualizer    import plot_graph_evolution, plot_all_histograms, plot_consecutive_periods_volumes
from src.similarity    import compute_all_similarities, print_similarity_summary
import gzip

DATA_PATH = 'data/sx-stackoverflow.txt'
N = 20


# How many source nodes to sample for closeness/betweenness centrality.
# Larger = more accurate distribution estimate, but linearly more BFS cost.
K_SAMPLE = 2000

# How many negative (non-edge) pairs to sample per real edge for the
# similarity/link-prediction step. Larger = more thorough Part III
# training/eval, but more computational heavy. So with RATIO = 5 we take negative_edges (non-existed) = 5 * len(positive_edges)
NEGATIVE_RATIO = 5

if __name__ == "__main__":
    os.makedirs('results', exist_ok=True)

    print("Loading and splitting data...")
    subsets, boundaries = load_and_split_data(DATA_PATH, N)

    dates = get_readable_dates(boundaries)
    print(f"Time range: {dates[0]} -> {dates[-1]}")

    graphs = build_graphs(subsets)
    infos = get_graphs_info(graphs)
    for info in infos:
        print(f"  Period {info['period']}: {info['nodes']:,} nodes, {info['edges']:,} edges")

    print("\nPart I: Computing centralities...")
    all_centralities = calculate_all_centralities(graphs, k_sample=K_SAMPLE)

    plot_graph_evolution(infos, dates)
    plot_all_histograms(all_centralities, dates)
    print("Part I completed.")

    with open('results/part1_centralities.pkl', 'wb') as f:
        pickle.dump({
            'all_centralities': all_centralities,
            'infos': infos,
            'dates': dates,
            'boundaries': boundaries,
            'N': N,
            'K_SAMPLE': K_SAMPLE,
        }, f, protocol=pickle.HIGHEST_PROTOCOL)
    print("Saved: results/part1_centralities.pkl")


    print("\nPart II: Computing similarities...")
    similarity_results = compute_all_similarities(graphs, negative_ratio=NEGATIVE_RATIO)
    plot_consecutive_periods_volumes(similarity_results, dates)
    print("Part II completed.")
    print_similarity_summary(similarity_results, dates=dates)

    with gzip.open('results/part2_similarity_results.pkl.gz', 'wb') as f:
        pickle.dump({
            'similarity_results': similarity_results,
            'dates': dates,
            'boundaries': boundaries,
            'N': N,
            'NEGATIVE_RATIO': NEGATIVE_RATIO,
            'seed': 42,
        }, f, protocol=pickle.HIGHEST_PROTOCOL)
    print("Saved: results/part2_similarity_results.pkl.gz")