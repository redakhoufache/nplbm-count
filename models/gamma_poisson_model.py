import numpy as np
from scipy.special import gammaln
from scipy.sparse import csr_matrix, csc_matrix
from models.base_nplbm import BaseNBPLBM
from models.priors import GammaPoissonPrior
from utils.probabilistic_utils import normalize_log_probs, sample_from_probs


class GammaPoissonNPLBM(BaseNBPLBM):
    """
    Gamma-Poisson NPLBM with a ROW-ONLY offset:

        x_ij ~ Poisson(d_i * theta_{z_i w_j}),   d_i = x_i. / mean(x_i.)

    Document length (the genuine nuisance) is normalised away, while column
    exposure stays 1 so that word-frequency structure remains available to the
    column clustering. Block exposure is therefore O_k * n_l, with
    O_k = sum_{i in k} d_i and n_l = number of columns in cluster l.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.Xr = csr_matrix(self.x)
        self.Xc = csc_matrix(self.x)

        Z_onehot = np.eye(self.K)[self.row_partition]
        W_onehot = np.eye(self.L)[self.col_partition]
        self.block_sums = Z_onehot.T @ self.x @ W_onehot

        # Constant terms of the Poisson log-pmf (data-only, computed once)
        self.log_factorial_const = np.sum(gammaln(self.x + 1))
        row_tot = np.asarray(self.x.sum(axis=1)).ravel().astype(np.float64)
        self.log_beta_const = row_tot @ np.log(self.row_offset)

    def _get_default_prior(self):
        return GammaPoissonPrior(a_phi=1.0, b_phi=1.0)

    def _remove_row_from_cluster(self, row_idx, cluster_label, S_il):
        self.block_sums[cluster_label, :] -= S_il
        self.count_row_cluster[cluster_label] -= 1
        self.offset_row_cluster[cluster_label] -= self.row_offset[row_idx]

        if self.count_row_cluster[cluster_label] == 0:
            self.count_row_cluster = np.delete(self.count_row_cluster, cluster_label)
            self.offset_row_cluster = np.delete(self.offset_row_cluster, cluster_label)
            self.block_sums = np.delete(self.block_sums, cluster_label, axis=0)

            mask = self.row_partition > cluster_label
            self.row_partition[mask] -= 1
            self.K -= 1
            if self.theta is not None:
                self.theta = np.delete(self.theta, cluster_label, axis=0)

    def _add_row_to_cluster(self, row_idx, new_cluster_label, S_il):
        if new_cluster_label == self.K:
            self.count_row_cluster = np.append(self.count_row_cluster, 1)
            self.offset_row_cluster = np.append(self.offset_row_cluster, self.row_offset[row_idx])
            self.block_sums = np.vstack([self.block_sums, np.zeros(self.L)])
            self.K += 1
            if self.theta is not None:
                self.theta = np.vstack([self.theta, np.zeros(self.L)])
        else:
            self.count_row_cluster[new_cluster_label] += 1
            self.offset_row_cluster[new_cluster_label] += self.row_offset[row_idx]
        self.block_sums[new_cluster_label, :] += S_il

    def _remove_col_from_cluster(self, col_idx, cluster_label, S_ik):
        self.block_sums[:, cluster_label] -= S_ik
        self.count_col_cluster[cluster_label] -= 1

        if self.count_col_cluster[cluster_label] == 0:
            self.count_col_cluster = np.delete(self.count_col_cluster, cluster_label)
            self.block_sums = np.delete(self.block_sums, cluster_label, axis=1)

            mask = self.col_partition > cluster_label
            self.col_partition[mask] -= 1
            self.L -= 1
            if self.theta is not None:
                self.theta = np.delete(self.theta, cluster_label, axis=1)

    def _add_col_to_cluster(self, col_idx, new_cluster_label, S_ik):
        if new_cluster_label == self.L:
            self.count_col_cluster = np.append(self.count_col_cluster, 1)
            self.block_sums = np.column_stack([self.block_sums, np.zeros(self.K)])
            self.L += 1
            if self.theta is not None:
                self.theta = np.column_stack([self.theta, np.zeros(self.K)])
        else:
            self.count_col_cluster[new_cluster_label] += 1

        self.block_sums[:, new_cluster_label] += S_ik

    def _compute_existing_cluster_log_scores(self, S_i, exposure_self, exposure_other, axis=0):
        # Vectorized over all existing clusters at once.
        # CRP weight uses cluster COUNTS; the Gamma rate uses cluster EXPOSURES.
        if axis == 0:
            block_mat = self.block_sums                  # (K, L)
            num_elements = self.count_row_cluster        # (K,)  CRP weight
            exposure_elements = self.offset_row_cluster  # (K,)  O_k
        else:
            block_mat = self.block_sums.T                # (L, K)
            num_elements = self.count_col_cluster        # (L,)  CRP weight
            exposure_elements = self.count_col_cluster.astype(np.float64)  # n_l

        a = self.prior.a_phi
        b = self.prior.b_phi
        exposure_to_add = exposure_self * exposure_other          # (D,)

        a_base = a + block_mat                                     # (C, D)
        b_base = b + exposure_elements[:, None] * exposure_other[None, :]

        term = (gammaln(S_i[None, :] + a_base) - gammaln(a_base)
                + a_base * np.log(b_base)
                - (S_i[None, :] + a_base) * np.log(exposure_to_add[None, :] + b_base))
        return term.sum(axis=1) + np.log(num_elements)             # (C,)

    def _compute_new_cluster_log_score(self, S_i, exposure_self, exposure_other,
                                       concentration_param):
        exposure_to_add = exposure_self * exposure_other
        return (np.log(concentration_param)
                + self.prior.log_prior_predictive(S_i, exposure_to_add))

    def _sample_membership(self, S_i, exposure_self, exposure_other,
                           concentration_param, axis=0):
        prob_existing = self._compute_existing_cluster_log_scores(
            S_i, exposure_self, exposure_other, axis)
        prob_new = self._compute_new_cluster_log_score(
            S_i, exposure_self, exposure_other, concentration_param)

        all_log_scores = np.concatenate([prob_existing, [prob_new]])
        probabilities = normalize_log_probs(all_log_scores)
        return sample_from_probs(probabilities)

    def _update_row_partition(self):
        for i in range(self.N):
            current_membership = self.row_partition[i]

            s, e = self.Xr.indptr[i], self.Xr.indptr[i + 1]
            cols = self.Xr.indices[s:e]
            S_il = np.bincount(self.col_partition[cols],
                               weights=self.Xr.data[s:e].astype(np.float64),
                               minlength=self.L)
            self._remove_row_from_cluster(i, current_membership, S_il)

            new_membership = self._sample_membership(
                S_i=S_il,
                exposure_self=self.row_offset[i],                       # d_i
                exposure_other=self.count_col_cluster.astype(np.float64),  # n_l
                concentration_param=self.alpha,
                axis=0
            )

            self.row_partition[i] = new_membership
            self._add_row_to_cluster(i, new_membership, S_il)

    def _update_col_partition(self):
        for j in range(self.P):
            current_membership = self.col_partition[j]

            s, e = self.Xc.indptr[j], self.Xc.indptr[j + 1]
            rows = self.Xc.indices[s:e]
            S_ik = np.bincount(self.row_partition[rows],
                               weights=self.Xc.data[s:e].astype(np.float64),
                               minlength=self.K)
            self._remove_col_from_cluster(j, current_membership, S_ik)

            new_membership = self._sample_membership(
                S_i=S_ik,
                exposure_self=1.0,                       # no column offset
                exposure_other=self.offset_row_cluster,  # O_k
                concentration_param=self.beta,
                axis=1
            )

            self.col_partition[j] = new_membership
            self._add_col_to_cluster(j, new_membership, S_ik)

    def _update_block_parameters(self):
        block_exposures = np.outer(self.offset_row_cluster, self.count_col_cluster)
        a_post, b_post = self.prior.get_posterior_params(self.block_sums, block_exposures)
        self.theta = np.random.gamma(shape=a_post, scale=1.0 / b_post)
        if self.sample_concentration:
            self._update_concentration_parameters()

    def _compute_log_likelihood(self):
        B_kl = np.outer(self.offset_row_cluster, self.count_col_cluster)
        num_active_blocks = self.K * self.L

        a = self.prior.a_phi
        b = self.prior.b_phi

        term1 = num_active_blocks * (a * np.log(b))
        term2 = np.sum(gammaln(self.block_sums + a))
        term3 = num_active_blocks * gammaln(a)
        term4 = np.sum((self.block_sums + a) * np.log(B_kl + b))

        return (term1 + term2 - term3 - term4
                - self.log_factorial_const + self.log_beta_const)