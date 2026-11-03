"""LG (Le & Gascuel 2008; the model the OrthoMaM simulations used, LG+G8) -> log-odds score matrices.
S_t(i,j) = log( P_ij(t) / pi_j )  (symmetric because LG is reversible). Optional discrete-gamma rates."""
import os, numpy as np
from scipy.linalg import expm
from scipy.stats import gamma as _gamma
ORDER = "ARNDCQEGHILKMFPSTWYV"
HERE = os.path.dirname(os.path.abspath(__file__))

def load_lg(path=os.path.join(HERE, "lg.dat")):
    nums = [float(x) for x in open(path).read().split()]
    S = np.zeros((20, 20)); k = 0
    for i in range(1, 20):
        for j in range(i):
            S[i, j] = S[j, i] = nums[k]; k += 1
    pi = np.array(nums[k:k + 20]); pi /= pi.sum()
    Q = S * pi[None, :]; np.fill_diagonal(Q, -Q.sum(1))
    Q /= -(pi * np.diag(Q)).sum()            # 1 expected substitution per site per unit time
    return Q, pi

def gamma_rates(alpha, k=8):
    """mean rate of each of k equal-probability gamma categories (Yang 1994)"""
    q = _gamma.ppf(np.linspace(0, 1, k + 1), a=alpha, scale=1 / alpha)
    from scipy.special import gammainc
    cdf = gammainc(alpha + 1, q * alpha); cdf[-1] = 1.0
    return np.diff(cdf) * k

def logodds(t, alpha=None):
    Q, pi = load_lg()
    if alpha is None:
        P = expm(Q * t)
    else:
        P = np.mean([expm(Q * t * r) for r in gamma_rates(alpha)], axis=0)
    return np.log(P / pi[None, :]), pi

def as_dict(M):
    return {(ORDER[i], ORDER[j]): M[i, j] for i in range(20) for j in range(20)}
