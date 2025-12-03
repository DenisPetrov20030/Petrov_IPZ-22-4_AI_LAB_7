import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import MeanShift, estimate_bandwidth
from itertools import cycle

X = np.loadtxt('data_clustering.txt', delimiter=',')

bandwidth_X = estimate_bandwidth(X, quantile=0.1, n_samples=len(X))

meanshift_model = MeanShift(bandwidth=bandwidth_X, bin_seeding=True)
meanshift_model.fit(X)

cluster_centers = meanshift_model.cluster_centers_
print('\nCenters of clusters:\n', cluster_centers)

labels = meanshift_model.labels_
num_clusters = len(np.unique(labels))
print("\nNumber of clusters in input data =", num_clusters)

plt.figure()
markers = 'o*xvs'
colors = cycle('bgrcmykbgrcmykbgrcmyk')

for i, (marker, color) in zip(range(num_clusters), zip(markers, colors)):
    
    my_members = labels == i
    cluster_center = cluster_centers[i]
    
    plt.plot(X[my_members, 0], X[my_members, 1], marker + color, markersize=8)
    
    plt.plot(cluster_center[0], cluster_center[1], 'o',
             markerfacecolor=color, markeredgecolor='black',
             markersize=10)

plt.title('Кластери, знайдені методом Mean Shift (K = %d)' % num_clusters)
plt.show()