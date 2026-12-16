import argparse

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import smib
from smib import read_csv

PROCEDURE = {'measured': 'A', 'estimated': 'C'}
STYLES = {'node': dict(color='#333333', marker='o', linestyle='--', label='Unconstrained'),
          'structured': dict(color='#0072B2', marker='s', linestyle='-', label='Structured')}
RCPARAMS = {'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
            'savefig.facecolor': 'white'}


def unit(r, plant, protocol):
    return (r['plant'] == plant and r['procedure'] == PROCEDURE[protocol] and float(r['sigma']) == 0.05
            and r['met_criteria'] == 'True')


def gain_error_points(plant, protocol, model):
    rows = [r for r in read_csv('restart_r01_cases.csv')
            if unit(r, plant, protocol) and r['model'] == model and r['nominal'] == 'True']
    draws = sorted({float(r['draw']) for r in rows})
    return [100 * float(np.median([float(r['eps_K']) for r in rows if float(r['draw']) == d])) for d in draws]


def weight_points(plant, protocol, model, R):
    rows = [r for r in read_csv('restart_weight_cases.csv') if unit(r, plant, protocol) and float(r['R']) == R]
    key = lambda r: (r['draw'], r['seed'], r['Pm'], r['protocol'], r['fraction'])
    by_model = {m: {key(r): r for r in rows if r['model'] == m} for m in STYLES}
    common = by_model['node'].keys() & by_model['structured'].keys()
    no_slip = [k for k in common if by_model['node'][k]['phase_slip'] == 'False'
               and by_model['structured'][k]['phase_slip'] == 'False'
               and by_model['node'][k]['reference_phase_slip'] == 'False']
    eps_K, e_c = [], []
    for d in sorted({float(r['draw']) for r in rows}):
        pulse = [r for r in rows if r['model'] == model and r['protocol'] == 'pulse' and float(r['draw']) == d]
        eps_K.append(100 * float(np.median([float(r['eps_K']) for r in pulse])))
        e_c.append(100 * float(np.median([float(by_model[model][k]['e_c']) for k in no_slip if float(k[0]) == d])))
    return eps_K, e_c


def figure(output):
    plt.rcParams.update(RCPARAMS)
    fig, ax = plt.subplots(figsize=(3.45, 2.25), layout='constrained')
    for model, style in STYLES.items():
        for i, protocol in enumerate(['measured', 'estimated']):
            values = gain_error_points('primary', protocol, model)
            x = i + (-.13 if model == 'node' else .13)
            jit = np.linspace(-.055, .055, len(values))
            ax.scatter(x + jit, values, s=20, facecolors='white', edgecolors=style['color'], marker=style['marker'],
                       label=style['label'] if i == 0 else None)
            ax.plot([x - .08, x + .08], [np.median(values)] * 2, color=style['color'], lw=2)
    ax.set(yscale='log', ylabel='Gain error (%)', xticks=[0, 1],
           xticklabels=['Measured starts (MS)', 'Estimated starts (ES)'])
    ax.legend(fontsize=7)
    ax.grid(axis='y', alpha=.2)
    path = output / 'structure_protocol.pdf'
    fig.savefig(path, metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)
    plt.rcdefaults()
    return path


def main():
    argparse.ArgumentParser().parse_args()
    output = smib.ROOT / 'out'
    output.mkdir(parents=True, exist_ok=True)
    print('Wrote', figure(output))


if __name__ == '__main__':
    main()
