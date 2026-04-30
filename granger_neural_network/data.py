import numpy as np
from scipy.integrate import odeint

def lorenz(x, t, F):
    p = len(x)
    dxdt = np.zeros(p)
    for i in range(p):
        dxdt[i] = (x[(i+1) % p] - x[(i-2) % p]) * x[(i-1) % p] - x[i] + F
    return dxdt

def simulate_lorenz_96(p, T, F=10.0, delta_t=0.1, sd=0.1,
                       burn_in=1000, seed=0):
    if seed is not None:
        np.random.seed(seed)
    x0 = np.random.normal(scale=0.01, size=p)
    t = np.linspace(0, (T + burn_in) * delta_t, T + burn_in)
    X = odeint(lorenz, x0, t, args=(F,))
    X += np.random.normal(scale=sd, size=(T + burn_in, p))
    GC = np.zeros((p, p), dtype=int)
    for i in range(p):
        GC[i, i] = 1
        GC[i, (i + 1) % p] = 1
        GC[i, (i - 1) % p] = 1
        GC[i, (i - 2) % p] = 1
    return X[burn_in:], GC

def simulate_var(p, T, lag, seed=0):
    np.random.seed(seed)
    A = np.zeros((lag, p, p))
    for k in range(lag):
        for i in range(p):
            A[k, i, i] = 0.1
            others = list(range(p))
            others.remove(i)
            chosen = np.random.choice(others, size=3, replace=False)
            for j in chosen:
                A[k, i, j] = 0.1
    X = np.zeros((T, p))
    for t in range(lag, T):
        for k in range(lag):
            X[t] += X[t-1-k] @ A[k].T
        X[t] += np.random.randn(p) * 0.1
    GC = (np.sum(np.abs(A), axis=0) > 0).astype(int)
    return X, GC