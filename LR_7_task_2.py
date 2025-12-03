import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans 
from sklearn.datasets import load_iris 
from sklearn.metrics import pairwise_distances_argmin 
import pandas as pd 

iris = load_iris() 
X = iris['data'] 
y = iris['target'] 

# 1. Кластеризація K-середніх
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10) 
kmeans.fit(X)
y_kmeans = kmeans.predict(X) 

centers = kmeans.cluster_centers_ 

comparison = pd.crosstab(y_kmeans, y, 
                         rownames=['Передбачений кластер'], 
                         colnames=['Реальний клас'])

print("Порівняння кластерів із реальними класами:")
print(comparison)

print("\nКоординати центрів кластерів:")
print(np.round(centers, 2))


plt.figure()
plt.scatter(X[:, 0], X[:, 1], c=y_kmeans, s=50, cmap='viridis') 

plt.scatter(centers[:, 0], centers[:, 1], c='black', s=200, alpha=0.5);
plt.title('K-means кластеризація (K=3) набору Iris')
plt.show() 

# 2. Демонстрація впливу випадкової ініціалізації 
def find_clusters(X, n_clusters, rseed=2): 
    rng = np.random.RandomState(rseed) 
    i = rng.permutation(X.shape[0])[:n_clusters] 
    centers = X[i]
    
    while True:
        labels = pairwise_distances_argmin(X, centers) 
        
        new_centers = np.array([X[labels == i].mean(0)
                                 for i in range(n_clusters)])
        
        if np.all(centers == new_centers):
            break
        centers = new_centers 
    
    return centers, labels 

