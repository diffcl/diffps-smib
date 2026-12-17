import sys
import tempfile
from pathlib import Path

import numpy as np

import make_fig3
import make_fig4
import make_fig5
import make_tables
import smib
from smib import PLANTS, read_csv

DJ_ATOL = 1e-14
TRACE_ATOL = 1e-7


def close(a, b, rtol, what, atol=1e-15):
    assert abs(a - b) <= rtol * abs(b) + atol, f'{what}: recomputed {a!r}, stored {b!r}'


def check_parameter_cases():
    est = {(r['method'], r['noise'], r['draw']): r for r in read_csv('identification_estimates.csv')}
    M, D, Pmax = PLANTS['light']
    reference = {}
    cases = read_csv('parameter_control_cases.csv')
    for r in cases:
        Pm = float(r['Pm'])
        e = est[r['method'], r['noise'], r['draw']]
        M_hat, D_hat = float(e['M_hat']), float(e['D_hat'])
        d_eq, A, B = smib.lin(M, D, Pmax, Pm)
        _, A_hat, B_hat = smib.lin(M_hat, D_hat, Pmax, Pm)
        K_star, K_hat = smib.lqr(A, B), smib.lqr(A_hat, B_hat)
        what = f"{r['method']} {r['noise']}_r{r['draw']} Pm={Pm}"
        close(np.linalg.norm(K_hat - K_star) / np.linalg.norm(K_star), float(r['eps_K']), 1e-6, what + ' eps_K')
        close(smib.cost(A, B, K_hat) / smib.cost(A, B, K_star) - 1, float(r['dJ']), 1e-4, what + ' dJ', atol=DJ_ATOL)
        if Pm not in reference:
            reference[Pm] = smib.simulate(M, D, Pmax, Pm, K_star)
        x_hat = smib.simulate(M, D, Pmax, Pm, K_hat)
        e_c = smib.response_discrepancy(x_hat, reference[Pm], np.array([d_eq, 0.0]))
        close(e_c, float(r['e_c']), 1e-4, what + ' e_c', atol=1e-10)
    return len(cases)


def jacobians(r):
    return (np.array([[float(r['A11']), float(r['A12'])], [float(r['A21']), float(r['A22'])]]),
            np.array([[float(r['B1'])], [float(r['B2'])]]))


def check_r01_cases():
    rows = [r for r in read_csv('r01_cases.csv') if r['model'] == 'dp']
    reference = {}
    for r in rows:
        M, D, Pmax = PLANTS[r['plant']]
        Pm = float(r['Pm'])
        d_eq, A, B = smib.lin(M, D, Pmax, Pm)
        A_hat, B_hat = jacobians(r)
        K_star, K_hat = smib.lqr(A, B), smib.lqr(A_hat, B_hat)
        what = f"{r['plant']} {r['model']} {r['starts']} s{r['sigma']} r{r['draw']} seed{r['seed']} Pm={r['Pm']}"
        close(np.linalg.norm(A_hat[1] - A[1]) / np.linalg.norm(A[1]), float(r['eps_A_phys']), 1e-6, what + ' eps_A_phys')
        close(np.linalg.norm(K_hat - K_star) / np.linalg.norm(K_star), float(r['eps_K']), 1e-6, what + ' eps_K')
        close(smib.cost(A, B, K_hat) / smib.cost(A, B, K_star) - 1, float(r['dJ']), 1e-4, what + ' dJ', atol=DJ_ATOL)
        if (r['plant'], Pm) not in reference:
            reference[r['plant'], Pm] = smib.simulate(M, D, Pmax, Pm, K_star)
        e_c = smib.response_discrepancy(smib.simulate(M, D, Pmax, Pm, K_hat), reference[r['plant'], Pm], np.array([d_eq, 0.0]))
        close(e_c, float(r['e_c']), 1e-4, what + ' e_c', atol=1e-10)
    return rows


def check_dp_traces():
    stored = np.load(make_fig3.STORED)
    d_eq, traces, shown = make_fig3.dp_response_traces()
    assert (shown['noise'], shown['draw']) == (str(stored['noise']), str(stored['draw'])), 'Fig. lqr-dp case differs'
    close(d_eq, float(stored['d_eq']), 1e-12, 'Fig. lqr-dp d_eq')
    diff = np.max(np.abs(np.array(traces) - stored['traces']))
    assert diff <= TRACE_ATOL, f'Fig. lqr-dp traces differ from results/lqr_dp_traces.npz by {diff:.1e}'
    return diff


def check_figure():
    reference = smib.ROOT / 'reference'
    names = ['lqr-dp-delta.png', 'lqr-dp-omega.png', 'structure_protocol.pdf', 'weight_response.pdf']
    with tempfile.TemporaryDirectory(prefix='smib-access-') as folder:
        make_fig3.figure_lqr_dp(Path(folder))
        make_fig4.figure(Path(folder))
        make_fig5.figure(Path(folder))
        for name in names:
            assert (Path(folder) / name).read_bytes() == (reference / name).read_bytes(), f'{name} differs from reference/'
    return names


def check_tables():
    reference = smib.ROOT / 'reference'
    with tempfile.TemporaryDirectory(prefix='smib-access-') as folder:
        names = [p.name for p in make_tables.write(Path(folder))]
        for name in names:
            assert (Path(folder) / name).read_bytes() == (reference / name).read_bytes(), f'{name} differs from reference/'
    return names


if __name__ == '__main__':
    n_param = check_parameter_cases()
    print(f'Table 3: {n_param} parameter-based cases recomputed (gain, linear cost, simulated e_c)')
    print(f'Table 5: {len(check_r01_cases())} DP rows, including the drive at 70 degrees, recomputed from stored Jacobians (gain, linear cost, simulated e_c)')
    print(f'Fig. 3 traces: max difference {check_dp_traces():.1e} from results/lqr_dp_traces.npz')
    print('Figs. 3-5 files identical to reference/: ' + ', '.join(check_figure()))
    print('Tables 2-7 and 9 files identical to reference/: ' + ', '.join(check_tables()))
    print('PASS')
    sys.exit(0)
