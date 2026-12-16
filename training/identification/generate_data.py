import torch

SIGMA, R = 0.05, 5
src = torch.load('data/mult_r0.pt', map_location='cpu')
t, y = src['t_true'], src['y_true']
rms = y.pow(2).mean(0).sqrt()
n_tr = src['t_train'].shape[0]
for r in range(1, R + 1):
    g = torch.Generator().manual_seed(100 + r)
    n = torch.randn(y.shape, generator=g, dtype=y.dtype)
    for kind, yn in [('mult', y * (1 + SIGMA * n)), ('add', y + SIGMA * rms * n)]:
        torch.save({'t_true': t, 'y_true': y, 'y_noise': yn,
                    't_train': t[:n_tr], 'y_train': yn[:n_tr], 't_valid': t[n_tr:], 'y_valid': yn[n_tr:],
                    'description': f'{kind} noise sigma={SIGMA}, realization {r} (seed {100 + r})'},
                   f'data/{kind}_r{r}.pt')
print('rms(delta), rms(omega) =', rms.tolist(), '| n_train =', n_tr)
