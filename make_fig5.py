import argparse

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import smib
from make_fig4 import RCPARAMS, STYLES, weight_points

RS = [1, 10, 100, 1000]
OFFSET = {'node': (.80, .92), 'structured': (1.09, 1.25)}
PANELS = [('primary', 'measured', 'Primary, MS'), ('primary', 'estimated', 'Primary, ES'),
          ('light', 'measured', 'Light, MS'), ('light', 'estimated', 'Light, ES')]


def figure(output):
    plt.rcParams.update(RCPARAMS)
    fig, axes = plt.subplots(2, 4, figsize=(7.1, 3.6), layout='constrained')
    for col, (plant, protocol, title) in enumerate(PANELS):
        points = {(model, R): weight_points(plant, protocol, model, R) for model in STYLES for R in RS}
        for row in range(2):
            ax = axes[row, col]
            for model, style in STYLES.items():
                medians = []
                for R in RS:
                    values = points[model, R][row]
                    medians.append(float(np.median(values)))
                    ax.scatter(np.array(R) * np.geomspace(*OFFSET[model], len(values)), values, s=9,
                               facecolors='white', edgecolors=style['color'], marker=style['marker'], lw=.6,
                               zorder=3)
                ax.plot(RS, medians, color=style['color'], linestyle=style['linestyle'], lw=1, label=style['label'])
            ax.set(xscale='log', yscale='log', xticks=RS)
            ax.grid(alpha=.2)
            if row == 0:
                ax.set_title(title)
            if row == 1:
                ax.set_xlabel('Input weight R')
            if col == 0:
                ax.set_ylabel('Gain error (%)' if row == 0 else 'Response error (%)')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside upper center', ncol=2, fontsize=7)
    path = output / 'weight_response.pdf'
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
