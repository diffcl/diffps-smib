import argparse

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

import smib
from smib import PLANTS, read_csv


def dp_response_traces():
    M, D, Pmax = PLANTS['light']
    Pm = 0.5
    cases = [r for r in read_csv('parameter_control_cases.csv') if r['method'] == 'dp' and float(r['Pm']) == Pm]
    shown = max(cases, key=lambda r: float(r['e_c']))
    est = next(r for r in read_csv('identification_estimates.csv')
               if r['method'] == 'dp' and r['noise'] == shown['noise'] and r['draw'] == shown['draw'])
    M_hat, D_hat = float(est['M_hat']), float(est['D_hat'])
    d_eq, A, B = smib.lin(M, D, Pmax, Pm)
    _, A_hat, B_hat = smib.lin(M_hat, D_hat, Pmax, Pm)
    K_star, K_hat = smib.lqr(A, B), smib.lqr(A_hat, B_hat)
    traces = [smib.simulate(M, D, Pmax, Pm, K) for K in (np.zeros_like(K_star), K_star, K_hat)]
    traces.append(smib.simulate(M_hat, D_hat, Pmax, Pm, K_hat))
    return d_eq, traces, shown


STORED = smib.ROOT / 'results' / 'lqr_dp_traces.npz'


def save_dp_traces(path):
    d_eq, traces, shown = dp_response_traces()
    np.savez(path, t=smib.T, d_eq=d_eq, traces=np.array(traces),
             noise=shown['noise'], draw=shown['draw'])


def plot_lqr_diff(t, traces, labels, figpath, ylabel, dlabel, target, control_start, disturbance_period):
    unc, star, hat, model = [np.asarray(x, dtype=float) for x in traces]
    mpl.rc('xtick', labelsize=18)
    mpl.rc('ytick', labelsize=18)
    fig, (ax, bx) = plt.subplots(2, 1, sharex=True, figsize=(8, 8),
                                 gridspec_kw=dict(height_ratios=[1.6, 1.0], hspace=0.08))
    styles = [(':', 'black', 1.5), ('--', 'maroon', 1.5), ('-.', 'teal', 1.5), ('-', 'blue', 1.5)]
    for y, lab, (ls, c, lw) in zip([unc, star, hat, model], labels, styles):
        ax.plot(t, y, ls, color=c, lw=lw, label=lab)
    ax.axhline(y=target, linewidth=1.5, color='gray', linestyle=':')
    for a in (ax, bx):
        a.axvspan(disturbance_period[0], disturbance_period[1], color='red', alpha=0.1)
        a.axvline(x=control_start, linewidth=1.5, color='green', linestyle=':')
        a.xaxis.set_minor_locator(AutoMinorLocator(2))
        a.grid(True, which='major', linestyle='-', alpha=0.4)
        a.tick_params(which='major', length=6, width=1.0)
        a.tick_params(which='minor', length=3, width=0.8)
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.grid(True, which='minor', linestyle=':', alpha=0.25)
    ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0), useMathText=True)
    ax.set_ylabel(ylabel, fontsize=18)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.02), fontsize=16, ncol=2, columnspacing=1.0,
              handlelength=1.8, frameon=False)
    for y, (ls, c, lw) in [(hat, styles[2]), (model, styles[3])]:
        d = np.abs(y - star)
        d[d == 0] = np.nan
        bx.semilogy(t, d, ls, color=c, lw=lw)
    bx.set_ylim(bottom=1e-9)
    bx.set_ylabel(dlabel, fontsize=18)
    bx.set_xlabel('t(s)', fontsize=18)
    fig.align_ylabels([ax, bx])
    plt.savefig(figpath, dpi=300, bbox_inches='tight')
    plt.close(fig)
    mpl.rcdefaults()


def figure_lqr_dp(output, source=STORED):
    stored = np.load(source)
    d_eq, traces = float(stored['d_eq']), stored['traces']
    labels = ['Uncontrolled (true)', r'True system, $K^*$', r'True system, $\hat{K}$', r'DP model, $\hat{K}$']
    for i, (s, yl, dl) in enumerate([('delta', r'$\delta(rad)$', r'$|\delta-\delta_{K^*}|$'),
                                     ('omega', r'$\omega(rad/s)$', r'$|\omega-\omega_{K^*}|$')]):
        plot_lqr_diff(smib.T, [x[i] for x in traces], labels, output / f'lqr-dp-{s}.png', yl, dl,
                      d_eq if i == 0 else 0.0, 2.0, [1.0, 2.0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--simulate', action='store_true', help='re-simulate the traces from the DP estimates first')
    simulate = parser.parse_args().simulate
    output = smib.ROOT / 'out'
    output.mkdir(parents=True, exist_ok=True)
    source = STORED
    if simulate:
        source = output / 'lqr_dp_traces.npz'
        save_dp_traces(source)
    figure_lqr_dp(output, source)
    print('Wrote', output / 'lqr-dp-delta.png', output / 'lqr-dp-omega.png')


if __name__ == '__main__':
    main()
