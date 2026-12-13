import numpy as np
import scipy.sparse as sp
from scipy.special import gammaln
from models.base_nplbm import BaseNBPLBM
from models.priors import CRTNBPrior
from utils.probabilistic_utils import normalize_log_probs, sample_from_probs


def _gl_ratio(x_int, r, axis, T=8):
    """
    Sum over `axis` of  gammaln(x + r) - gammaln(r), for INTEGER x.

    Uses the exact identity  gammaln(x+r) - gammaln(r) = sum_{t=0}^{x-1} log(r+t),
    which avoids two expensive gammaln evaluations for the small counts that
    dominate text data. Entries with x > T fall back to the gammaln form.
    """
    other = 1 - axis
    # For small matrices the masking loop costs more than the two gammaln calls,
    # so fall back to the direct form there (identical result either way).
    if r.size < 20000:
        xb = x_int[None, :] if axis == 1 else x_int[:, None]
        return np.sum(gammaln(xb + r) - gammaln(r), axis=axis)

    out = np.zeros(r.shape[other])
    small = x_int <= T
    if small.any():
        xs = x_int[small]
        rs = r[:, small] if axis == 1 else r[small, :]
        for t in range(int(xs.max())):
            m = xs > t
            sub = rs[:, m] if axis == 1 else rs[m, :]
            out += np.log(sub + t).sum(axis=axis)
    if not small.all():
        big = ~small
        xb = x_int[big]
        rb = r[:, big] if axis == 1 else r[big, :]
        xb = xb[None, :] if axis == 1 else xb[:, None]
        out += np.sum(gammaln(xb + rb) - gammaln(rb), axis=axis)
    return out


class CRTNegativeBinomialNPLBM(BaseNBPLBM):
    """
    CRT-augmented Negative Binomial NPLBM with a ROW-ONLY offset.

        x_ij ~ NB(d_i * phi_{z_i w_j},  eta_{z_i w_j}),   d_i = x_i. / mean(x_i.)

    Putting the offset in the dispersion keeps full conjugacy:
      * E[x_ij] = d_i * phi_kl * eta/(1-eta)   -> scales with document length
      * eta_kl | . ~ Beta(a_p + S_kl,  b_p + phi_kl * O_k * n_l)
      * M_kl ~ Poisson(-phi_kl * O_k * n_l * log(1-eta_kl))  (CRT augmentation)
        so phi_kl | . ~ Gamma(a_phi + M_kl,  b_phi - O_k * n_l * log(1-eta_kl))
    with O_k = sum_{i in k} d_i replacing the plain cluster count n_k, and
    columns carrying no offset so word-frequency structure stays visible.
    Set use_row_offset=False to recover the original (offset-free) model.
    """

    def __init__(self, *args, m_aux=1, **kwargs):
        self.m_aux = m_aux
        super().__init__(*args, **kwargs)

        self.x_csr = sp.csr_matrix(self.x)
        self.x_csc = sp.csc_matrix(self.x)
        self.nz_i, self.nz_j = np.nonzero(self.x)
        self.nz_v = self.x[self.nz_i, self.nz_j].astype(np.float64)
        self.d_nz = self.row_offset[self.nz_i]          # d_i on non-zero entries

        self.phi, self.p_mat = self.prior.sample_params(size=(self.K, self.L))

    def _get_default_prior(self):
        return CRTNBPrior(a_phi=1.0, b_phi=1.0, a_p=1.0, b_p=1.0)

    def _delete_row_cluster(self, cluster_label):
        self.count_row_cluster = np.delete(self.count_row_cluster, cluster_label)
        self.offset_row_cluster = np.delete(self.offset_row_cluster, cluster_label)
        mask = self.row_partition > cluster_label
        self.row_partition[mask] -= 1
        self.K -= 1

        self.phi = np.delete(self.phi, cluster_label, axis=0)
        self.p_mat = np.delete(self.p_mat, cluster_label, axis=0)

    def _delete_col_cluster(self, cluster_label):
        self.count_col_cluster = np.delete(self.count_col_cluster, cluster_label)
        mask = self.col_partition > cluster_label
        self.col_partition[mask] -= 1
        self.L -= 1

        self.phi = np.delete(self.phi, cluster_label, axis=1)
        self.p_mat = np.delete(self.p_mat, cluster_label, axis=1)

    def _row_cache(self):
        # Constant part over ALL columns (zeros included), per unit of d_i:
        # sum_l n_l * phi_kl * log(1 - eta_kl); scaled by d_i at use site.
        return (np.log(self.p_mat),
                (self.phi * np.log1p(-self.p_mat)) @ self.count_col_cluster)

    def _col_cache(self):
        # Zeros contribute sum_k O_k * phi_kl * log(1 - eta_kl) for a column.
        return (np.log(self.p_mat),
                self.offset_row_cluster @ (self.phi * np.log1p(-self.p_mat)))

    def _update_row_partition(self):
        log_p, C_unit = self._row_cache()
        indptr, indices, data = self.x_csr.indptr, self.x_csr.indices, self.x_csr.data

        for i in range(self.N):
            current_z = self.row_partition[i]
            d_i = self.row_offset[i]
            s, e = indptr[i], indptr[i + 1]
            cols_nz = indices[s:e]
            x_nz = data[s:e]
            x_int = x_nz.astype(np.int64)

            self.count_row_cluster[current_z] -= 1
            self.offset_row_cluster[current_z] -= d_i
            was_singleton = self.count_row_cluster[current_z] == 0
            if was_singleton:
                # Neal (2000), Alg. 8: a singleton's own parameter is KEPT as
                # auxiliary component k^- + 1; only m-1 are drawn from G_0.
                phi_kept = self.phi[current_z].copy()
                p_kept = self.p_mat[current_z].copy()
                self._delete_row_cluster(current_z)
                log_p, C_unit = self._row_cache()

            w_nz = self.col_partition[cols_nz]

            # Always m_aux auxiliary components in total.
            if was_singleton:
                if self.m_aux > 1:
                    phi_rest, p_rest = self.prior.sample_params(size=(self.m_aux - 1, self.L))
                    phi_new = np.vstack([phi_kept, phi_rest])
                    p_new = np.vstack([p_kept, p_rest])
                else:
                    phi_new = phi_kept[None, :]
                    p_new = p_kept[None, :]
            else:
                phi_new, p_new = self.prior.sample_params(size=(self.m_aux, self.L))

            # EXISTING clusters: shape is d_i * phi_{k, w_j}
            shape_nz = d_i * self.phi[:, w_nz]
            ll_existing = (d_i * C_unit
                           + _gl_ratio(x_int, shape_nz, axis=1)
                           + (x_nz * log_p[:, w_nz]).sum(axis=1))
            ll_existing += np.log(self.count_row_cluster)

            # NEW clusters (auxiliary draws)
            shape_new_nz = d_i * phi_new[:, w_nz]
            C_new = d_i * ((phi_new * np.log1p(-p_new)) @ self.count_col_cluster)
            ll_new = (C_new
                      + _gl_ratio(x_int, shape_new_nz, axis=1)
                      + (x_nz * np.log(p_new[:, w_nz])).sum(axis=1))
            ll_new += np.log(self.alpha / self.m_aux)

            all_scores = np.concatenate([ll_existing, ll_new])
            new_z = sample_from_probs(normalize_log_probs(all_scores))

            if new_z >= self.K:
                winning_idx = new_z - self.K
                self.count_row_cluster = np.append(self.count_row_cluster, 1)
                self.offset_row_cluster = np.append(self.offset_row_cluster, d_i)
                self.phi = np.vstack([self.phi, phi_new[winning_idx]])
                self.p_mat = np.vstack([self.p_mat, p_new[winning_idx]])

                self.row_partition[i] = self.K
                self.K += 1
                log_p, C_unit = self._row_cache()
            else:
                self.row_partition[i] = new_z
                self.count_row_cluster[new_z] += 1
                self.offset_row_cluster[new_z] += d_i

    def _update_col_partition(self):
        log_p, C = self._col_cache()
        indptr, indices, data = self.x_csc.indptr, self.x_csc.indices, self.x_csc.data

        for j in range(self.P):
            current_w = self.col_partition[j]
            s, e = indptr[j], indptr[j + 1]
            rows_nz = indices[s:e]
            x_nz = data[s:e]
            x_int = x_nz.astype(np.int64)

            self.count_col_cluster[current_w] -= 1
            was_singleton = self.count_col_cluster[current_w] == 0
            if was_singleton:
                # Neal (2000), Alg. 8: keep the singleton's own parameter as the
                # first auxiliary component; draw only m-1 from G_0.
                phi_kept = self.phi[:, current_w].copy()
                p_kept = self.p_mat[:, current_w].copy()
                self._delete_col_cluster(current_w)
                log_p, C = self._col_cache()

            z_nz = self.row_partition[rows_nz]
            d_nz = self.row_offset[rows_nz]           # d_i of the non-zero rows

            # Always m_aux auxiliary components in total.
            if was_singleton:
                if self.m_aux > 1:
                    phi_rest, p_rest = self.prior.sample_params(size=(self.m_aux - 1, self.K))
                    phi_new = np.vstack([phi_kept, phi_rest])
                    p_new = np.vstack([p_kept, p_rest])
                else:
                    phi_new = phi_kept[None, :]
                    p_new = p_kept[None, :]
            else:
                phi_new, p_new = self.prior.sample_params(size=(self.m_aux, self.K))

            # EXISTING clusters: shape is d_i * phi_{z_i, l}
            x_col = x_nz[:, None]
            shape_col = d_nz[:, None] * self.phi[z_nz, :]
            ll_existing = (C
                           + _gl_ratio(x_int, shape_col, axis=0)
                           + (x_col * log_p[z_nz, :]).sum(axis=0))
            ll_existing += np.log(self.count_col_cluster)

            # NEW clusters (auxiliary draws)
            shape_new_nz = phi_new[:, z_nz] * d_nz[None, :]
            C_new = (phi_new * np.log1p(-p_new)) @ self.offset_row_cluster
            ll_new = (C_new
                      + _gl_ratio(x_int, shape_new_nz, axis=1)
                      + (x_nz * np.log(p_new[:, z_nz])).sum(axis=1))
            ll_new += np.log(self.beta / self.m_aux)

            all_scores = np.concatenate([ll_existing, ll_new])
            new_w = sample_from_probs(normalize_log_probs(all_scores))

            if new_w >= self.L:
                winning_idx = new_w - self.L
                self.count_col_cluster = np.append(self.count_col_cluster, 1)
                self.phi = np.column_stack([self.phi, phi_new[winning_idx]])
                self.p_mat = np.column_stack([self.p_mat, p_new[winning_idx]])

                self.col_partition[j] = self.L
                self.L += 1
                log_p, C = self._col_cache()
            else:
                self.col_partition[j] = new_w
                self.count_col_cluster[new_w] += 1

    def _update_block_parameters(self):
        k_nz = self.row_partition[self.nz_i]
        l_nz = self.col_partition[self.nz_j]
        flat = k_nz * self.L + l_nz

        # CRT auxiliary variables with the offset-scaled dispersion d_i * phi_kl
        M_nz = self.prior.sample_crt(self.nz_v, self.d_nz * self.phi[k_nz, l_nz])

        size = self.K * self.L
        S_kl = np.bincount(flat, weights=self.nz_v, minlength=size).reshape(self.K, self.L)
        M_kl = np.bincount(flat, weights=M_nz, minlength=size).reshape(self.K, self.L)

        # Offset-weighted block exposure: O_k * n_l  (replaces n_k * n_l)
        E_kl = np.outer(self.offset_row_cluster, self.count_col_cluster)

        # eta | . ~ Beta(a_p + S_kl, b_p + phi_kl * O_k * n_l)
        a_post_p = self.prior.a_p + S_kl
        b_post_p = self.prior.b_p + (E_kl * self.phi)
        self.p_mat = np.random.beta(a_post_p, b_post_p)
        self.p_mat = np.clip(self.p_mat, 1e-10, 1.0 - 1e-10)

        # phi | . ~ Gamma(a_phi + M_kl, b_phi - O_k * n_l * log(1 - eta_kl))
        a_post_phi = self.prior.a_phi + M_kl
        rate_post_phi = self.prior.b_phi - (E_kl * np.log1p(-self.p_mat))
        self.phi = np.random.gamma(a_post_phi, 1.0 / rate_post_phi)
        self.phi = np.clip(self.phi, 1e-10, np.inf)

        if self.sample_concentration:
            self._update_concentration_parameters()

    def _compute_log_likelihood(self):
        # Zeros contribute d_i * phi * log(1 - eta), aggregated as O_k * n_l
        E_kl = np.outer(self.offset_row_cluster, self.count_col_cluster)
        ll = np.sum(E_kl * self.phi * np.log1p(-self.p_mat))

        k_nz = self.row_partition[self.nz_i]
        l_nz = self.col_partition[self.nz_j]
        shape_nz = self.d_nz * self.phi[k_nz, l_nz]
        p_nz = self.p_mat[k_nz, l_nz]

        ll += np.sum(gammaln(self.nz_v + shape_nz) - gammaln(shape_nz)
                     - gammaln(self.nz_v + 1.0) + self.nz_v * np.log(p_nz))
        return ll