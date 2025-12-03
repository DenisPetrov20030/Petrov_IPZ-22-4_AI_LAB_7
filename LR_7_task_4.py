import numpy as np
import matplotlib.pyplot as plt
from sklearn import cluster
from sklearn import covariance 
from sklearn.preprocessing import StandardScaler # Для нормалізації

input_file = 'data_clustering.txt'

X = np.loadtxt(input_file, delimiter=',')
print(f"Завантажено {X.shape[0]} точок даних.")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

af = cluster.AffinityPropagation(random_state=5)
af.fit(X_scaled) 

labels = af.labels_
cluster_centers_indices = af.cluster_centers_indices_
num_labels = len(cluster_centers_indices)

# 4. Вивід результатів
print(f"Кількість знайдених кластерів: {num_labels}")
print("Координати центроїдів (зразків):")
print(scaler.inverse_transform(af.cluster_centers_))

print("\nРозподіл точок за кластерами:")
for i in range(num_labels):
    cluster_points = np.where(labels == i)[0]
    print(f"Cluster {i+1} (Points: {len(cluster_points)}) => First 5 indices: {cluster_points[:5]}")

plt.figure(figsize=(8, 6))

unique_labels = np.unique(labels)
colors = plt.cm.Spectral(np.linspace(0, 1, len(unique_labels)))

for k, col in zip(unique_labels, colors):
    if k == -1: 
        col = 'k'
        marker = '.'
    
    class_member_mask = (labels == k)
    
    xy = X[class_member_mask]
    plt.plot(xy[:, 0], xy[:, 1], 'o', markerfacecolor=col,
             markeredgecolor='k', markersize=6)
    
    cluster_center = X[cluster_centers_indices[k]]
    plt.plot(cluster_center[0], cluster_center[1], 'x', markerfacecolor=col,
             markeredgecolor='k', markersize=12, markeredgewidth=3)

plt.title(f'Кластеризація методом Affinity Propagation (K = {num_labels})')
plt.xlabel("Ознака")
plt.show()