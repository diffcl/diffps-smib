import sys, json, time
import numpy as np
import torch
from diffps.config import DEVICE, read_Params
from diffps.data import load_Data
from diffps.net import DP_SMIB, iGPINN_SMIB
from diffps.train import train_DP, train_iGPINN


class Log:
    def __init__(self): self.s = {}
    def add_scalar(self, tag, v, step): self.s.setdefault(tag, []).append(v)
    def close(self): pass


model = sys.argv.pop(1)
args = read_Params(ifile='params.yaml')
torch.set_default_dtype(torch.float32)
torch.manual_seed(args.seed)
np.random.seed(args.seed)
_, _, t_tr, y_tr, t_va, y_va = (a.to(DEVICE) for a in load_Data(args))
log, t0 = Log(), time.time()
if model == 'dp':
    args.lr = 1e-2
    net, best = train_DP(DP_SMIB(args), t_tr, y_tr, t_va, y_va, args, log)
    net.load_state_dict(best)
else:
    args.lambda_data, args.lambda_grad = 1.0, 0.0
    net, best = train_iGPINN(iGPINN_SMIB(args), t_tr, y_tr, t_va, y_va, args, log)
M, D = (float(p) for p in net.physics_params())
tag = f"{model}_{args.data.removesuffix('.pt')}"
key = 'DP' if model == 'dp' else 'iGPINN'
json.dump(dict(M=M, D=D, err_M=abs(M - 0.1) / 0.1, err_D=abs(D - 0.01) / 0.01, wall_s=time.time() - t0,
               M_hist=log.s[f'{key}/M'], D_hist=log.s[f'{key}/D']), open(f'results/{tag}.json', 'w'))
print(tag, M, D)
