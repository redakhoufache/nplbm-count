from scipy.optimize import linear_sum_assignment
from models.priors import CRTNBPrior, GammaPoissonPrior
import numpy as np

def get_nb_prior(X_matrix):
    g_mean = np.mean(X_matrix)
    g_var = np.var(X_matrix)

    phi_g = (g_mean ** 2) / (g_var - g_mean)
    phi_g = float(np.clip(phi_g, 0.1, 100000.0))
    a_phi = 2.0
    b_phi = a_phi / phi_g
    return CRTNBPrior(a_phi=a_phi, b_phi=b_phi, a_p=1.0, b_p=1.0)

def get_poisson_prior(X_matrix):
    a_phi = 2.0
    e_theta = float(X_matrix.mean())
    b_phi = a_phi / e_theta if e_theta > 0 else 1.0
    return GammaPoissonPrior(a_phi=a_phi, b_phi=b_phi)

def generate_poisson_dataset(N=1000, P=600, K=5, L=4, random_state=42):

    rng = np.random.default_rng(random_state)

    row_probs = np.array([0.25, 0.10, 0.25, 0.20, 0.20])
    col_probs = np.array([0.20, 0.10, 0.30, 0.40])

    true_lambda = np.array([
        [6.0, 4.0, 5.5, 4.5],  # Ligne 0
        [4.0, 6.0, 4.5, 5.5],  # Ligne 1
        [5.5, 4.5, 6.0, 4.0],  # Ligne 2
        [4.5, 5.5, 4.0, 6.0],  # Ligne 3
        [5.0, 5.0, 5.0, 5.0]   # Ligne 4 (Bruit de fond plat)
    ])

    true_z = rng.choice(K, size=N, p=row_probs)
    true_w = rng.choice(L, size=P, p=col_probs)

    lambda_matrix = true_lambda[true_z[:, None], true_w]
    X = rng.poisson(lambda_matrix)

    return X, true_z, true_w

def generate_nb_dataset(N=1000, P=600, K=5, L=4, random_state=42):

    rng = np.random.default_rng(random_state)

    row_probs = np.array([0.25, 0.25, 0.20, 0.15, 0.15])
    col_probs = np.array([0.30, 0.40, 0.10, 0.20])

    true_phi = np.array([
        [0.8, 2.0, 0.8, 2.0],
        [2.0, 0.8, 2.0, 0.8],
        [0.8, 0.8, 0.8, 2.0],
        [2.0, 2.0, 0.8, 0.8],
        [1.0, 1.0, 1.0, 1.0]
    ])

    true_p = np.array([
        [0.45, 0.55, 0.45, 0.55],
        [0.55, 0.45, 0.55, 0.45],
        [0.48, 0.48, 0.48, 0.52],
        [0.52, 0.48, 0.48, 0.48],
        [0.50, 0.50, 0.50, 0.50]
    ])

    true_z = rng.choice(K, size=N, p=row_probs)
    true_w = rng.choice(L, size=P, p=col_probs)

    phi_matrix = true_phi[true_z[:, None], true_w]
    p_matrix = true_p[true_z[:, None], true_w]

    X = rng.negative_binomial(phi_matrix, 1.0 - p_matrix)
    return X, true_z, true_w

def accuracy_score(labels_true, labels_pred):
    """
    Computes the clustering accuracy.
    """
    labels_true = np.array(labels_true)
    labels_pred = np.array(labels_pred)
    max_label = max(int(labels_pred.max()), int(labels_true.max())) + 1
    match_matrix = np.zeros((max_label, max_label), dtype=np.int64)
    for i in range(labels_true.shape[0]):
        match_matrix[int(labels_true[i]), int(labels_pred[i])] -= 1
    indices = linear_sum_assignment(match_matrix)
    accuracy = -1*np.sum(match_matrix[indices]) / labels_pred.size
    return accuracy

def normalize_log_probs(log_probs):
    max_log = np.max(log_probs)
    exp_probs = np.exp(log_probs - max_log)
    return exp_probs / np.sum(exp_probs)

def sample_from_probs(probs):
    return np.random.choice(len(probs), p=probs)

def get_cluster_counts(partition):
    if partition.size == 0:
        return np.array([], dtype=int)
    return np.bincount(partition)
