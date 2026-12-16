import sys, json, time
import numpy as np
import torch
from diffps.config import DEVICE, read_Params
from diffps.data import load_Data
from diffps.net import iGPINN_SMIB
from diffps.train import train_iGPINN


class Log:
    def __init__(self): self.s = {}
    def add_scalar(self, tag, v, step): self.s.setdefault(tag, []).append(v)
    def close(self): pass


variant = sys.argv.pop(1)
assert variant in ('noisyic', 'noic')
args = read_Params(ifile='params.yaml')
torch.set_default_dtype(torch.float32)
torch.manual_seed(args.seed)
np.random.seed(args.seed)
_, _, t_tr, y_tr, t_va, y_va = (a.to(DEVICE) for a in load_Data(args))
args.lambda_data, args.lambda_grad = 1.0, 0.0
if variant == 'noisyic':
    args.delta0, args.omega0 = (float(v) for v in y_tr[0])
else:
    args.lambda_ic = 0.0
log, t0 = Log(), time.time()
net, _ = train_iGPINN(iGPINN_SMIB(args), t_tr, y_tr, t_va, y_va, args, log)
M, D = (float(p) for p in net.physics_params())
tag = f"pinn_{variant}_{args.data.removesuffix('.pt')}"
json.dump(dict(M=M, D=D, err_M=abs(M - 0.1) / 0.1, err_D=abs(D - 0.01) / 0.01, wall_s=time.time() - t0,
               ic_target=[args.delta0, args.omega0], lambda_ic=args.lambda_ic,
               M_hist=log.s['iGPINN/M'], D_hist=log.s['iGPINN/D']), open(f'results/{tag}.json', 'w'))
print(tag, M, D)
