import numpy as np

class KMeans:
    def __init__(self, K: int, max_iter: int = 100) -> None:
        self.K = K
        self.max_iter = max_iter
        self.centroids = None

    def init_centroids(self, X: np.ndarray):
        N = X.shape[0]
        return X[np.random.choice(N, self.K, replace=False)]

    def assign_labels(self, X: np.ndarray):
        D = np.linalg.norm(X[:, None, :] - self.centroids[None, :, :], axis=2) # (N, K)
        return np.argmin(D, axis=1)   #(N,)

    def has_converged(self, new_centroids: np.ndarray, centroids: np.ndarray):
        return (new_centroids - centroids != 0).sum() == 0

    def update_centroids(self, X: np.ndarray, labels: np.ndarray):
        d = X.shape[1]
        centroids = np.zeros((self.K, d))
        for k in range(self.K):
            Xk = X[labels == k, :] # (N_k, d)
            centroids[k] = np.mean(Xk, axis=0) if Xk.shape[0] > 0 else self.centroids[k]
        return centroids

    def fit(self, X: np.ndarray) -> tuple:
        self.centroids = self.init_centroids(X)

        for _ in range(self.max_iter):
            labels = self.assign_labels(X)
            new_centroids = self.update_centroids(X, labels)
            if self.has_converged(new_centroids, self.centroids):
                break
            self.centroids = new_centroids
        return self.centroids, labels
