import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def plot_centrality_histograms(all_centralities , dates, measure_name, log_yscale=False):
    """
    Creates one figure with N subplots (one per time period)
    showing the histogram of a specific centrality measure.

    Parameters:
        all_centralities : list of N dicts (output of calculate_all_centralities)
        dates            : list of N+1 readable date strings
        measure_name     : str → 'degree', 'closeness', 'betweenness', 
                                 'eigenvector', 'katz'
        log_yscale       :  used for measures with a huge spike
                            near 0 and a long, otherwise-invisible tail
                            (degree, eigenvector, betweenness, katz).
                            Leave False for measures with a normal,
                            spread-out distribution (closeness), where a
                            log scale wouldn't help and could distort
                            how the bump reads.
    """
    N = len(all_centralities)
    cols = 5
    rows = (N + cols - 1) // cols   # ceiling division
    
    fig, axes = plt.subplots(rows, cols, figsize=(20, rows * 4))
    axes = axes.flatten()   # easier to index
    
    for i, centrality_dict in enumerate(all_centralities):
        scores = list(centrality_dict[measure_name].values())
        axes[i].hist(scores, bins=50, density=True, color='steelblue', edgecolor = 'white')
        axes[i].set_title(f"Period {i+1}\n{dates[i]}", fontsize=9)
        axes[i].set_xlabel('Score')
        if log_yscale:
            axes[i].set_yscale('log')
            axes[i].set_ylabel('Relative Frequency (log scale)')
        else:
            axes[i].set_ylabel('Relative Frequency')

    # Hide unused subplots if N not divisible by cols
    for j in range(N, len(axes)):
        axes[j].set_visible(False)
    
    fig.suptitle(f'{measure_name.capitalize()} Centrality Distribution', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'results/{measure_name}_centrality_histograms.png', dpi=150)
    plt.close()
    print(f"Saved: results/{measure_name}_centrality_histograms.png")   

def plot_all_histograms(all_centralities, dates):
    """
    Calls plot_centrality_histograms for all 5 centrality measures.
    Produces 5 separate figures saved to results/ folder.

    Parameters:
        all_centralities : list of N dicts (output of calculate_all_centralities)
        dates            : list of N+1 readable date strings
    """
    measure_names = ['degree', 'closeness', 'betweenness', 'eigenvector', 'katz']
    # degree/eigenvector/betweenness/katz are heavily right-skewed (huge
    # spike near 0, long thin tail) - log y-scale makes the tail visible.
    # closeness is a normal, spread-out bump, not skewed this way - leave
    # it on a linear scale.
    log_scale_measures = {'degree', 'eigenvector', 'betweenness', 'katz'}

    for measure in measure_names:
        plot_centrality_histograms(
            all_centralities, dates, measure,
            log_yscale=(measure in log_scale_measures)
        )

def plot_graph_evolution(stats, dates):
    '''
    Line plot showing how |V| and |E| evolve across N periods.
    '''
    periods = [s['period'] for s in stats]
    nodes = [s['nodes'] for s in stats]
    edges = [s['edges'] for s in stats]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

    ax1.plot(periods, nodes, marker ='o', color='steelblue', linewidth=2)
    ax1.set_title('Number of active nodes |V| per period')
    ax1.set_xlabel('Time period')
    ax1.set_ylabel('|V|')
    ax1.set_xticks(periods)
    ax1.set_xticklabels([dates[i] for i in range(len(periods))], 
                         rotation=45, ha='right')
    ax1.grid(True, alpha=0.3)

    ax2.plot(periods, edges, marker='o', color='coral', linewidth=2)
    ax2.set_title('Number of Edges |E| per Period')
    ax2.set_xlabel('Time Period')
    ax2.set_ylabel('|E|')
    ax2.set_xticks(periods)
    ax2.set_xticklabels([dates[i] for i in range(len(periods))], 
                         rotation=45, ha='right')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/graph_evolution.png', dpi=150)
    plt.close()
    print("Saved: results/graph_evolution.png")

def plot_consecutive_periods_volumes(results, dates):
    """
    Plots |V*|, |E*_train|, |E*_test| as functions
    of consecutive period pairs.
    Required by Part II Question 1.

    Parameters:
        results : output of compute_all_similarities()
        dates   : list of N+1 readable date strings
    """
    x_labels = [
    f"({dates[i]},\n{dates[i+1]})" 
    for i in range(len(results))
    ]
    x = range(len(results))

    v_star_sizes = [r['V_star_size'] for r in results]
    e_train_sizes = [r['E_train_size'] for r in results]
    e_test_sizes = [r['E_test_size'] for r in results]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

    # Plot 1: persistent nodes evolution
    ax1.plot(x, v_star_sizes, marker='o',
             color='steelblue', linewidth=2)
    ax1.set_title('Number of common Nodes |V*| per Period Pair')
    ax1.set_ylabel('|V*|')
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, rotation=45, ha='right')
    ax1.grid(True, alpha=0.3)

    # Plot 2: restricted edges evolution
    ax2.plot(x, e_train_sizes, marker='o',
             color='coral', linewidth=2, label='E* train (Tj)')
    ax2.plot(x, e_test_sizes,  marker='s',
             color='green', linewidth=2, label='E* test (Tj+1)')
    ax2.set_title('Restricted Edges |E*| per Period Pair')
    ax2.set_ylabel('|E*|')
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, rotation=45, ha='right')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('results/part2_volumes.png', dpi=150)
    plt.close()
    print("Saved: results/part2_volumes.png")