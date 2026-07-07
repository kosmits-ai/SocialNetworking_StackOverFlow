import networkx as nx

#builds one undirected NetworkX graph per time period
#returns a list of NetworkX Graph objects
def build_graphs(subsets):
    #Create a list of graphs
    graphs = []
    for subset in subsets:
        G = nx.Graph()
        G.add_edges_from(subset)
        graphs.append(G)

    return graphs

#return a dictionary of information about each graph in graphs list
def get_graphs_info(graphs):
    infos = []
    for i, G in enumerate(graphs):
        infos.append({
            'period': i + 1,
            'nodes': G.number_of_nodes(),
            'edges': G.number_of_edges()
        })
    return infos

