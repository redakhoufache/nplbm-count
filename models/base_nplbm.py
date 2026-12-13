from abc import ABC, abstractmethod
import time
import numpy as np
from utils.probabilistic_utils import get_cluster_counts, accuracy_score
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

class BaseNBPLBM(ABC):
    def __init__(self, x, alpha=1.0, beta=1.0, init_row_partition=None,
                 init_col_partition=None, prior=None, sample_concentration=False,
                 a_alpha=1.0, b_alpha=1.0, a_beta=1.0, b_beta=1.0,
                 use_row_offset=True):
        self.x = x
        self.N, self.P = x.shape

        self.sample_concentration = sample_concentration
        self.a_alpha, self.b_alpha = a_alpha, b_alpha
        self.a_beta, self.b_beta = a_beta, b_beta

        if sample_concentration:
            self.alpha = a_alpha / b_alpha
            self.beta = a_beta / b_beta
        else:
            self.alpha = alpha
            self.beta = beta

        if prior is None:
            self.prior = self._get_default_prior()
        else:
            self.prior = prior

        if init_row_partition is None:
            self.row_partition = np.zeros(self.N, dtype=int)
        else:
            self.row_partition = np.array(init_row_partition, dtype=int)

        if init_col_partition is None:
            self.col_partition = np.zeros(self.P, dtype=int)
        else:
            self.col_partition = np.array(init_col_partition, dtype=int)

        self.count_row_cluster = get_cluster_counts(self.row_partition)
        self.count_col_cluster = get_cluster_counts(self.col_partition)

        self.K = np.count_nonzero(self.count_row_cluster)
        self.L = np.count_nonzero(self.count_col_cluster)

        # ROW-ONLY offset: beta_ij = d_i, with d_i = x_i. / mean(x_i.) (mean 1).
        # Columns get no offset (col exposure == 1) so that word-frequency
        self.use_row_offset = use_row_offset
        row_tot = np.asarray(self.x.sum(axis=1)).ravel().astype(np.float64)
        if use_row_offset and row_tot.mean() > 0:
            self.row_offset = row_tot / row_tot.mean()
        else:
            self.row_offset = np.ones(self.N)
        self.row_offset = np.maximum(self.row_offset, 1e-12)

        # Aggregated row exposure per row-cluster; columns use plain counts.
        self.offset_row_cluster = np.bincount(
            self.row_partition, weights=self.row_offset, minlength=self.K)

        self.theta = None
        self.loglikelihood = -np.inf

    def __str__(self):
        return (f"Discrete NPLBM - Data: {self.N}x{self.P} | "
                f"Row Clusters: {self.K} | Col Clusters: {self.L} | "
                f"Alpha: {self.alpha}, Beta: {self.beta}")

    @abstractmethod
    def _get_default_prior(self):
        pass

    @abstractmethod
    def _update_row_partition(self):
        pass

    @abstractmethod
    def _update_col_partition(self):
        pass

    @abstractmethod
    def _update_block_parameters(self):
        pass

    @abstractmethod
    def _compute_log_likelihood(self):
        pass

    @staticmethod
    def _sample_concentration(conc, n, k, a, b):
        eta = np.random.beta(conc + 1.0, n)
        log_eta = np.log(eta)
        rate = b - log_eta
        odds = (a + k - 1.0) / (n * rate)
        pi = odds / (1.0 + odds)
        shape = a + k if np.random.rand() < pi else a + k - 1.0
        return np.random.gamma(shape, 1.0 / rate)

    def _update_concentration_parameters(self):
        self.alpha = self._sample_concentration(
            self.alpha, self.N, self.K, self.a_alpha, self.b_alpha)
        self.beta = self._sample_concentration(
            self.beta, self.P, self.L, self.a_beta, self.b_beta)

    def fit(self, n_iters=100, true_row_labels=None, true_col_labels=None,
            verbose=True, save_partitions=False, compute_scores=True):
        self.loglikelihood_history = [np.nan]
        self.K_history = [self.K]
        self.L_history = [self.L]
        self.alpha_history = [self.alpha]
        self.beta_history = [self.beta]

        if save_partitions:
            self.row_partition_history = [self.row_partition]
            self.col_partition_history = [self.col_partition]

        if compute_scores and true_row_labels is not None:
            self.ari_rows_history = [adjusted_rand_score(true_row_labels, self.row_partition)]
            self.nmi_rows_history = [normalized_mutual_info_score(true_row_labels, self.row_partition)]
            self.acc_rows_history = [accuracy_score(true_row_labels, self.row_partition)]

        if compute_scores and true_col_labels is not None:
            self.ari_cols_history = [adjusted_rand_score(true_col_labels, self.col_partition)]
            self.nmi_cols_history = [normalized_mutual_info_score(true_col_labels, self.col_partition)]
            self.acc_cols_history = [accuracy_score(true_col_labels, self.col_partition)]

        history = []

        for m in range(n_iters):
            iter_start_time = time.time()

            self._update_row_partition()
            self._update_col_partition()
            self._update_block_parameters()

            iter_time = time.time() - iter_start_time

            self.K_history.append(self.K)
            self.L_history.append(self.L)
            self.alpha_history.append(self.alpha)
            self.beta_history.append(self.beta)

            if save_partitions:
                self.row_partition_history.append(self.row_partition.copy())
                self.col_partition_history.append(self.col_partition.copy())

            record = {"iteration": m + 1, "time_sec": iter_time, "K": self.K, "L": self.L}

            if compute_scores:
                self.loglikelihood = self._compute_log_likelihood()
                self.loglikelihood_history.append(self.loglikelihood)
                record["log_likelihood"] = self.loglikelihood

                msg = f"Iteration {m + 1}/{n_iters} : K={self.K}, L={self.L} | LL: {self.loglikelihood:.2f}"

                if true_row_labels is not None:
                    ari_r = adjusted_rand_score(true_row_labels, self.row_partition)
                    nmi_r = normalized_mutual_info_score(true_row_labels, self.row_partition)
                    acc_r = accuracy_score(true_row_labels, self.row_partition)
                    self.ari_rows_history.append(ari_r)
                    self.nmi_rows_history.append(nmi_r)
                    self.acc_rows_history.append(acc_r)
                    record.update({"ARI_row": ari_r, "NMI_row": nmi_r, "ACC_row": acc_r,
                                   "alpha": self.alpha, "beta": self.beta})
                    msg += f" | Row [ARI: {ari_r:.4f}, NMI: {nmi_r:.4f}, ACC: {acc_r:.4f}]"
                    msg += f" | alpha={self.alpha:.3f}, beta={self.beta:.3f}"

                if true_col_labels is not None:
                    ari_c = adjusted_rand_score(true_col_labels, self.col_partition)
                    nmi_c = normalized_mutual_info_score(true_col_labels, self.col_partition)
                    acc_c = accuracy_score(true_col_labels, self.col_partition)
                    self.ari_cols_history.append(ari_c)
                    self.nmi_cols_history.append(nmi_c)
                    self.acc_cols_history.append(acc_c)
                    record.update({"ARI_col": ari_c, "NMI_col": nmi_c, "ACC_col": acc_c})
                    msg += f" | Col [ARI: {ari_c:.4f}, NMI: {nmi_c:.4f}, ACC: {acc_c:.4f}]"

                if verbose:
                    print(msg)

            history.append(record)

        return history