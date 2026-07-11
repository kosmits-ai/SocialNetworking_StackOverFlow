from datetime import datetime


def load_and_split_data(filepath, N):
    edges = []

    #Load all edges of the dataset
    #dataset is in the shape of (SOURCE, DEST, TIMESTAMP)
    with open(filepath, 'r') as file:
        for line in file:
            parts = line.strip().split()
            source = int(parts[0])
            dest = int(parts[1])
            timestamp = int(parts[2])
            edges.append((source, dest, timestamp))

    #Find min and max timestamp
    tmin = min(e[2] for e in edges)
    tmax = max(e[2] for e in edges)

    delta_T = tmax - tmin

    #Compute N+1 boundary points
    delta_t = delta_T / N

    boundaries = [tmin + j * delta_t for j in range(N+1)]

    subsets = [[] for _ in range(N)]

    #Assign each data point to the correct period cluster
    for source, target, timestamp in edges:
        #ignore self-loops
        if source == target:
            continue
        
        period_index = int((timestamp - tmin) / delta_t)

        period_index = min(period_index, N - 1)

        #Helps to structure undirected graph. (8,9) and (9,8) become the same. Easier to remove duplicates later.
        subsets[period_index].append((min(source, target), max(source, target)))

    return subsets, boundaries
        

#Transform timestamps to dates for a better readability in graphs / histograms
def get_readable_dates(boundaries):
    return [datetime.fromtimestamp(t).strftime('%Y-%m-%d') for t in boundaries]


        