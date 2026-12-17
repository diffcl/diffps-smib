import argparse
import math

import numpy as np
from scipy import stats

import smib
from smib import PLANTS, read_csv

PROCEDURE = {'MS': 'A', 'ES': 'C'}
NOISE = [('mult', 'Multiplicative'), ('add', 'Additive')]


def fmt(x):
    return f'{x:.3g}'


def mantissa(mean, std, digits):
    k = math.floor(math.log10(mean))
    if round(mean / 10 ** k, digits) >= 10:
        k += 1
    return f'{mean / 10 ** k:.{digits}f}', f'{std / 10 ** k:.{digits}f}', k


def median(values):
    return float(np.median(values))


def table2():
    rows = read_csv('identification_estimates.csv') + read_csv('identification_additional.csv')
    M, D, _ = PLANTS['light']
    groups = [('dp', [r'\multirow{2}{*}{DP}', '']), ('pinn', ['PINN', r'$\xb(0)$']),
              ('pinn_noisy_start', ['PINN', r'$\tilde{\xb}(0)$']), ('pinn_no_start_term', ['PINN', 'none']),
              ('oe', [r'\multirow{2}{*}{OE}', ''])]
    lines = []
    for method, labels in groups:
        if lines:
            lines.append(r'\midrule')
        for label, (noise, name) in zip(labels, NOISE):
            sel = [r for r in rows if r['method'] == method and r['noise'] == noise and 1 <= int(r['draw']) <= 5]
            cells = []
            for column, true in (('M_hat', M), ('D_hat', D)):
                e = np.array([abs(float(r[column]) / true - 1) for r in sel])
                a, b, k = mantissa(e.mean(), e.std(), 2)
                cells.append(rf'$({a}\pm{b})\times10^{{{k}}}$')
            lines.append(' & '.join([label, name] + cells) + r' \\')
    return lines


def table3():
    rows = read_csv('parameter_control_cases.csv')
    lines = []
    for method in ['DP', 'PINN', 'OE']:
        sel = [r for r in rows if r['method'] == method.lower()]
        cells = []
        for column in ['eps_K', 'dJ', 'e_c']:
            x = np.array([float(r[column]) for r in sel])
            a, b, k = mantissa(x.mean(), x.std(), 1)
            cells.append(rf'$({a}\pm{b}){{\cdot}}10^{{{k}}}$')
        lines.append(' & '.join([method] + cells) + r' \\')
    return lines


def r01_runs():
    return [r for r in read_csv('restart_r01_cases.csv')
            if float(r['sigma']) == 0.05 and r['met_criteria'] == 'True' and r['nominal'] == 'True']


def table4():
    rows = r01_runs()
    lines = []
    for plant in ['light', 'primary']:
        for starts in ['MS', 'ES']:
            for model, name in [('node', 'NODE'), ('structured', 'Structured NODE')]:
                sel = [r for r in rows if r['plant'] == plant and r['model'] == model
                       and r['procedure'] == PROCEDURE[starts]]
                cells = [fmt(100 * median([float(r[c]) for r in sel])) for c in ['eps_A_phys', 'eps_K', 'dJ', 'e_c']]
                lines.append(' & '.join([plant, name, starts, str(len(sel))] + cells) + r' \\')
    return lines


def table5():
    rows = [r for r in read_csv('r01_cases.csv') if r['model'] == 'dp' and abs(float(r['Pm']) - 0.4698) > 1e-4]
    lines = []
    for starts, sigma in [('MS', '0.0'), ('MS', '0.05'), ('ES', '0.05')]:
        sel = [r for r in rows if r['starts'] == starts and float(r['sigma']) == float(sigma)]
        cells = [fmt(100 * median([float(r[c]) for r in sel])) for c in ['D_error', 'eps_A_phys', 'eps_K', 'dJ', 'e_c']]
        lines.append(' & '.join([starts, sigma] + cells) + r' \\')
    return lines


def table6():
    rows = [r for r in read_csv('restart_weight_cases.csv')
            if float(r['sigma']) == 0.05 and r['met_criteria'] == 'True']
    key = lambda r: (r['draw'], r['seed'], r['Pm'], r['protocol'], r['fraction'])
    lines = []
    for plant in ['light', 'primary']:
        for starts in ['ES', 'MS']:
            for R in [1, 10, 100, 1000]:
                sel = [r for r in rows if r['plant'] == plant and r['procedure'] == PROCEDURE[starts]
                       and float(r['R']) == R]
                by_model = {m: {key(r): r for r in sel if r['model'] == m} for m in ['node', 'structured']}
                common = by_model['node'].keys() & by_model['structured'].keys()
                no_slip = [k for k in common if by_model['node'][k]['phase_slip'] == 'False'
                           and by_model['structured'][k]['phase_slip'] == 'False'
                           and by_model['node'][k]['reference_phase_slip'] == 'False']
                values = {}
                for m in ['node', 'structured']:
                    pulse = [r for r in sel if r['model'] == m and r['protocol'] == 'pulse']
                    values[m] = [100 * median([float(r[c]) for r in pulse]) for c in ['eps_K', 'damping_relative_error']]
                    values[m] += [100 * median([float(by_model[m][k][c]) for k in no_slip]) for c in ['e_c', 'dJ_nl']]
                cells = [f'{fmt(u)} / {fmt(s)}' for u, s in zip(values['node'], values['structured'])]
                if values['structured'][0] > values['node'][0]:
                    cells[0] += r'$\dagger$'
                group = ''
                if R == 1:
                    group = (r'\midrule' if lines else '') + rf'\multirow{{4}}{{*}}{{{plant.capitalize()}, $\sigma=0.05$, {starts}}}'
                lines.append(' & '.join([group, str(R)] + cells) + r' \\')
    return lines


def fnum(x, d):
    s = f'{x:.{d}f}'
    return '0.' + '0' * d if s.lstrip('-') == '0.' + '0' * d else s


def table7():
    rows = r01_runs() + [r for r in read_csv('procedure_r01_cases.csv') if r['nominal'] == 'True']
    fix, nc = r'^{\mathrm{fix}}', r'^{\mathrm{nc}}'
    name = {'A': r'\mathrm{MS}_{10}', 'C': r'\mathrm{ES}_{60}', 'B': r'\mathrm{MS}_{60}' + fix,
            'E': r'\mathrm{ES}_{60}' + nc, "A'": r'\mathrm{MS}_{10}' + fix}
    layout = [('C', 'A', 'All four settings'), None,
              ('B', 'A', 'Segment length, positions'), ('E', 'B', 'Start estimation'), ('C', 'E', 'Continuity'), None,
              ('C', 'B', 'Start estimation, continuity'), None,
              ("A'", 'A', 'Segment positions'), ('B', "A'", 'Fixed segment configuration')]
    lines = []
    for row in layout:
        if row is None:
            lines.append(r'\midrule')
            continue
        left, right, change = row
        cells = []
        for plant in ['primary', 'light']:
            for model in ['node', 'structured']:
                eps = {p: {(r['draw'], r['seed'], r['Pm']): float(r['eps_K']) for r in rows
                           if r['plant'] == plant and r['model'] == model and r['procedure'] == p} for p in (left, right)}
                pairs = eps[left].keys() & eps[right].keys()
                draws = sorted({k[0] for k in pairs}, key=float)
                med = np.array([median([100 * (eps[left][k] - eps[right][k]) for k in pairs if k[0] == d]) for d in draws])
                mean = med.mean()
                half = stats.t.ppf(0.975, len(med) - 1) * med.std(ddof=1) / math.sqrt(len(med))
                d = 2 if half >= 0.1 else 3
                cells.append(f'${fnum(mean, d)}$ $[{fnum(mean - half, d)},{fnum(mean + half, d)}]$')
        lines.append(' & '.join([f'${name[left]}-{name[right]}$', change] + cells) + r' \\')
    return lines


def num(x):
    d = 0 if abs(x) >= 100 else 1 if abs(x) >= 10 else 2
    return f'{x:.{d}f}'


def table9():
    rows = read_csv('actuator_cases.csv')
    contrasts = [('MS, S$-$U', ('node', 'A'), ('structured', 'A')), ('ES, S$-$U', ('node', 'C'), ('structured', 'C')),
                 ('U, ES$-$MS', ('node', 'A'), ('node', 'C')), ('S, ES$-$MS', ('structured', 'A'), ('structured', 'C'))]
    lines = []
    for R in ['0.1', '1000']:
        if lines:
            lines.append(r'\midrule')
        for i, (label, left, right) in enumerate(contrasts):
            cells = []
            for plant in ['primary', 'light']:
                state0 = None
                for ratio in ['0', '0.02', '0.1']:
                    eps = {side: {(r['draw'], r['seed']): float(r['eps_K']) for r in rows
                                  if r['plant'] == plant and r['ratio'] == ratio and r['R'] == R
                                  and (r['model'], r['procedure']) == side} for side in (left, right)}
                    units = sorted(eps[left], key=lambda k: (int(k[0]), int(k[1])))
                    draws = sorted({int(k[0]) for k in units})
                    med = [float(np.median([100 * (eps[right][k] - eps[left][k]) for k in units if int(k[0]) == d]))
                           for d in draws]
                    mean = float(np.mean(med))
                    half = float(stats.t.ppf(0.975, len(med) - 1) * np.std(med, ddof=1) / np.sqrt(len(med)))
                    lo, hi = mean - half, mean + half
                    state = 'lower' if hi < 0 else 'higher' if lo > 0 else 'includes_0'
                    if ratio == '0':
                        state0 = state
                    cell = f'$[{num(lo)},{num(hi)}]$'
                    cells.append(f'{{\\boldmath {cell}}}' if state0 != 'includes_0' and state == state0 else cell)
            lines.append(' & '.join([R if i == 0 else '', label] + cells) + r' \\')
    return lines


TABLES = {2: table2, 3: table3, 4: table4, 5: table5, 6: table6, 7: table7, 9: table9}


def write(output):
    paths = []
    for n, make in TABLES.items():
        path = output / f'table{n}.tex'
        path.write_text('\n'.join(make()) + '\n')
        paths.append(path)
    return paths


def main():
    argparse.ArgumentParser().parse_args()
    output = smib.ROOT / 'out'
    output.mkdir(parents=True, exist_ok=True)
    for path in write(output):
        print('Wrote', path)


if __name__ == '__main__':
    main()
