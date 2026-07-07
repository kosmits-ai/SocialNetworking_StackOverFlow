from src.loader        import load_and_split_data, get_readable_dates
from src.graph_builder import build_graphs, get_graphs_info
from src.centrality    import calculate_all_centralities
from src.visualizer    import plot_graph_evolution, plot_all_histograms, plot_consecutive_periods_volumes
from src.similarity    import compute_all_similarities

import os

if __name__ == "__main__":
    DATA_PATH = 'data/sx-stackoverflow.txt'
    N = 10

    os.makedirs('results', exist_ok=True)

    print("Loading and splitting data...")
    subsets, boundaries = load_and_split_data(DATA_PATH, N)
    
    dates = get_readable_dates(boundaries)
    print(f"Time range: {dates[0]} → {dates[-1]}")

    graphs = build_graphs(subsets)
    infos = get_graphs_info(graphs)

    print("\nPart I: Computing centralities...")
    all_centralities = calculate_all_centralities(graphs)

    plot_graph_evolution(infos, dates)
    plot_all_histograms(all_centralities, dates)
    print("Part I completed.")

    print("\nPart II: Computing similarities...")
    similarity_results = compute_all_similarities(graphs)
    plot_consecutive_periods_volumes(similarity_results, dates)
    print("Part II completed.")