import json
import numpy as np
import torch
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

PM, PMAX = 0.5, 1.0
M_TRUE, D_TRUE = 0.1, 0.01


def simulate(M, D, x0, t):
    f = lambda _, x: [x[1], (PM - PMAX * np.sin(x[0]) - D * x[1]) / M]
    return solve_ivp(f, (t[0], t[-1]), x0, t_eval=t, method='DOP853', rtol=1e-10, atol=1e-12).y.T


def fit(t, y, estimate_ic):
    x0_obs = y[0]

    def res(p):
        M, D = np.exp(p[0]), np.exp(p[1])
        x0 = p[2:4] if estimate_ic else x0_obs
        return (simulate(M, D, x0, t) - y).ravel()

    p0 = [np.log(0.693), np.log(0.693)] + (list(x0_obs) if estimate_ic else [])
    sol = least_squares(res, p0, method='trf', x_scale='jac', xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=2000)
    return np.exp(sol.x[0]), np.exp(sol.x[1]), sol


files = {'mult_r0': 'data/mult_r0.pt'}
files.update({f'{k}_r{r}': f'data/{k}_r{r}.pt' for k in ['mult', 'add'] for r in range(1, 6)})
out = {}
for name, fn in files.items():
    d = torch.load(fn, map_location='cpu')
    M, D, sol = fit(d['t_train'].double().numpy(), d['y_train'].double().numpy(), True)
    out[name] = dict(M=M, D=D, err_M=abs(M - 0.1) / 0.1, err_D=abs(D - 0.01) / 0.01, status=int(sol.status))
    print(f"{name:8s} M={M:.6f} D={D:.6f} err_M={out[name]['err_M']:.2e} err_D={out[name]['err_D']:.2e}")
json.dump(out, open('results/oe.json', 'w'), indent=1)
