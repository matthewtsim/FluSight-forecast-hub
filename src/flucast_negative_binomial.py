"""Penalized NB2 likelihood with a log link and horizon-specific dispersion."""

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import digamma, expit, gammaln


def fit_counts(design, counts, offsets, horizons, penalty):
    design = csr_matrix(design)
    counts = np.asarray(counts)
    offsets = np.asarray(offsets)
    horizons = np.asarray(horizons)
    n_coef = design.shape[1]
    n_leads = int(horizons.max()) + 1
    log_factorial = gammaln(counts + 1)

    def objective(parameters):
        beta = parameters[:n_coef]
        log_size = parameters[n_coef:][horizons]
        size = np.exp(log_size)
        log_mean = offsets + design @ beta
        log_odds = log_mean - log_size
        log_p = -np.logaddexp(0, log_odds)
        log_q = -np.logaddexp(0, -log_odds)
        log_likelihood = (gammaln(counts + size) - gammaln(size) - log_factorial
                          + size * log_p + counts * log_q)
        loss = -log_likelihood.sum() + 0.5 * np.dot(penalty * beta, beta)
        mean_score = counts * expit(-log_odds) - size * expit(log_odds)
        beta_gradient = penalty * beta - design.T @ mean_score
        size_score = size * (digamma(counts + size) - digamma(size) + log_p) - mean_score
        shape_gradient = -np.bincount(horizons, weights=size_score, minlength=n_leads)
        return loss, np.concatenate((beta_gradient, shape_gradient))

    initial = np.zeros(n_coef + n_leads)
    result = minimize(objective, initial, jac=True, method="L-BFGS-B",
                      bounds=[(None, None)] * n_coef + [(-7, 9)] * n_leads,
                      options={"maxiter": 500, "ftol": 1e-9})
    if not result.success:
        raise ValueError(f"Negative binomial fit failed: {result.message}")
    return result.x[:n_coef], np.exp(result.x[n_coef:])
