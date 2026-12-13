import numpy as np
from abc import ABC, abstractmethod
from scipy.special import gammaln
from scipy.stats import poisson, nbinom


class BasePrior(ABC):
    @abstractmethod
    def sample_params(self):
        pass

    @abstractmethod
    def log_likelihood(self, data, params):
        pass


class GammaPoissonPrior(BasePrior):
    """
    Conjugate Gamma-Poisson prior.
    """

    def __init__(self, a_phi=1.0, b_phi=1.0):
        self.a_phi = a_phi
        self.b_phi = b_phi

    def get_posterior_params(self, block_sum, block_size):
        return self.a_phi + block_sum, self.b_phi + block_size

    def log_predictive_likelihood(self, S_il, a_post, b_post, sizes_to_add):
        """
        Computes the predictive log-likelihood of a vector component.
        """
        term1 = gammaln(S_il + a_post) - gammaln(a_post)
        term2 = a_post * np.log(b_post)
        term3 = (S_il + a_post) * np.log(sizes_to_add + b_post)
        return np.sum(term1 + term2 - term3)

    def log_prior_predictive(self, S_il, block_sizes):
        """
        Computes the marginal score when creating a completely new cluster.
        """
        term1 = self.a_phi * np.log(self.b_phi)
        term2 = gammaln(S_il + self.a_phi) - gammaln(self.a_phi)
        term3 = (S_il + self.a_phi) * np.log(block_sizes + self.b_phi)
        return np.sum(term1 + term2 - term3)

    def sample_params(self):
        return {'lambda': np.random.gamma(self.a_phi, 1.0 / self.b_phi)}

    def log_likelihood(self, data, params):
        return np.sum(poisson.logpmf(data, params['lambda']))

class CRTNBPrior(BasePrior):
    """
    Prior for the Negative Binomial model with CRT augmentation.
    """
    def __init__(self, a_phi=1.0, b_phi=1.0, a_p=1.0, b_p=1.0):
        self.a_phi = a_phi
        self.b_phi = b_phi
        self.a_p = a_p
        self.b_p = b_p

    def sample_params(self, size=None):
        phi = np.random.gamma(self.a_phi, 1.0 / self.b_phi, size=size)
        p = np.random.beta(self.a_p, self.b_p, size=size)
        return phi, p

    def log_likelihood(self, data, params):
        phi, p = params
        return np.sum(nbinom.logpmf(data, phi, 1 - p))


    def sample_crt(self, x, phi):
        original_shape = x.shape
        x_flat = x.ravel()
        phi_flat = phi.ravel()

        nz_idx = np.nonzero(x_flat)[0]
        if len(nz_idx) == 0:
            return np.zeros_like(x, dtype=int)

        x_nz = x_flat[nz_idx]
        phi_nz = phi_flat[nz_idx]

        sort_idx = np.argsort(x_nz)[::-1]
        x_sort = x_nz[sort_idx]
        phi_sort = phi_nz[sort_idx]
        m_sort = np.zeros_like(x_sort, dtype=int)

        max_x = int(x_sort[0])
        active_len = len(x_sort)

        for t in range(1, max_x + 1):
            while active_len > 0 and x_sort[active_len - 1] < t:
                active_len -= 1

            if active_len == 0:
                break

            p_slice = phi_sort[:active_len]
            prob = p_slice / (p_slice + t - 1.0)

            m_sort[:active_len] += (np.random.rand(active_len) < prob).astype(int)

        m_nz = np.zeros_like(x_nz, dtype=int)
        m_nz[sort_idx] = m_sort

        m_final = np.zeros_like(x_flat, dtype=int)
        m_final[nz_idx] = m_nz

        return m_final.reshape(original_shape)