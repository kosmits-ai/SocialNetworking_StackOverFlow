from src.loader        import load_and_split_data, get_readable_dates
from src.graph_builder import build_graphs, get_graphs_info
from src.centrality    import calculate_all_centralities
from src.visualizer    import plot_graph_evolution, plot_all_histograms
import os

if __name__ == "__main__":
    DATA_PATH = 'data/sx-stackoverflow.txt'
    N = 10

    os.makedirs('results', exist_ok=True)

    subsets, boundaries = load_and_split_data(DATA_PATH, N)
    dates = get_readable_dates(boundaries)

    graphs = build_graphs(subsets)
    infos = get_graphs_info(graphs)

    all_centralities = calculate_all_centralities(graphs)

    plot_graph_evolution(infos, dates)
    plot_all_histograms(all_centralities, dates)