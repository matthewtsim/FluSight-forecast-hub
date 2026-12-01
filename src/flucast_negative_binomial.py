"""Penalized NB2 likelihood with a log link and horizon-specific dispersion."""

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import digamma, expit, gammaln


def fit_counts(design, counts, offsets, horizons, penalty, volatility=None):
    design = csr_matrix(design)
    counts = np.asarray(counts)
    offsets = np.asarray(offsets)
    horizons = np.asarray(horizons)
    n_coef = design.shape[1]
    n_leads = int(horizons.max()) + 1
    log_factorial = gammaln(counts + 1)

    def objective(parameters):
        beta = parameters[:n_coef]
        log_size = parameters[n_coef:n_coef + n_leads][horizons]
        if volatility is not None:
            slopes = parameters[n_coef + n_leads:]
            raw_log_size = log_size + slopes[horizons] * volatility
            log_size = np.clip(raw_log_size, -7, 9)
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
        if volatility is not None:
            size_score *= (raw_log_size >= -7) & (raw_log_size <= 9)
        shape_gradient = -np.bincount(horizons, weights=size_score, minlength=n_leads)
        gradients = [beta_gradient, shape_gradient]
        if volatility is not None:
            slope_penalty = 40
            loss += 0.5 * slope_penalty * np.dot(slopes, slopes)
            slope_score = np.bincount(horizons, weights=size_score * volatility, minlength=n_leads)
            gradients.append(slope_penalty * slopes - slope_score)
        return loss, np.concatenate(gradients)

    bounds = [(None, None)] * n_coef + [(-7, 9)] * n_leads
    if volatility is not None:
        bounds += [(None, None)] * n_leads
    initial = np.zeros(len(bounds))
    result = minimize(objective, initial, jac=True, method="L-BFGS-B",
                      bounds=bounds,
                      options={"maxiter": 500, "ftol": 1e-9})
    if not result.success:
        raise ValueError(f"Negative binomial fit failed: {result.message}")
    coefficients = result.x[:n_coef]
    sizes = np.exp(result.x[n_coef:n_coef + n_leads])
    if volatility is not None:
        return coefficients, sizes, result.x[n_coef + n_leads:]
    return coefficients, sizes
