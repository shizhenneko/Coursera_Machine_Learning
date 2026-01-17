import numpy as np

def find_closest_centroids(X,centroids):
    K = centroids.shape[0]
    idx = np.zeros(X.shape[0],dtype=int)
    for i in range(X.shape[0]):
        min_dist = float('inf')
        for k in range(K):
            dist = np.sum((X[i,:] - centroids[k,:])**2)
            if dist < min_dist:
                min_dist = dist
                idx[i] = k
    return idx

def compute_centroids(X,idx,K):
    m,n = X.shape
    centroids = np.zeros((K,n))
    for k in range(K):
        points = X[idx == k]
        centroids[k,:] = np.mean(points,axis=0)