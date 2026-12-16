import os
import torch

from diffps.config import read_Params
from diffps.data import generate_Data

def save(path, t, y_true, y_obs, n, desc):
    torch.save({'t_true': t, 'y_true': y_true, 'y_noise': y_obs, 't_train': t[:n], 'y_train': y_obs[:n],
                't_valid': t[n:], 'y_valid': y_obs[n:], 'description': desc}, path)


def main(args):
    n = int(args.split * args.n_point)
    for sigma in [0.05]:
        for r in range(1, 6):
            g = torch.Generator().manual_seed(int(round(100000 * sigma)) + r)
            for k in range(1, 5):
                d = torch.load(os.path.join('data', f'data_Pm0{k}.pt'), map_location='cpu')
                t, y = d['t_true'].cpu(), d['y_true'].cpu()
                y_obs = y * (1 + sigma * torch.randn(y.shape, generator=g))
                save(os.path.join('data', f'noisy_s{sigma}_r{r}_Pm0{k}.pt'), t, y, y_obs, n,
                     f'data_Pm0{k} with multiplicative noise sigma={sigma}, draw {r}')
    args.delta0, args.omega0, args.P_m = 0.1, 0.1, 0.3
    t, y = (a.cpu() for a in generate_Data(args))
    ref = torch.load(os.path.join('data', 'data_Pm03.pt'), map_location='cpu')['y_true'].cpu()
    assert torch.allclose(y, ref, atol=1e-5), (y - ref).abs().max()
    print('self-check PASS (generate_Data reproduces data_Pm03.pt)')


if __name__ == '__main__':
    args = read_Params()
    torch.set_default_dtype(torch.float32)
    main(args)
