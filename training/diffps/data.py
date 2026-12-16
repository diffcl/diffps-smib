import os
import torch

from torchdiffeq import odeint
from .net import ODE_SMIB
from .config import DEVICE

def generate_Data(args):
    t = torch.linspace(args.t_init, args.t_final, args.n_point, device=DEVICE)
    y0 = torch.tensor([args.delta0, args.omega0], device=DEVICE)
    ode = ODE_SMIB(args).to(DEVICE)
    with torch.no_grad():
        y = odeint(ode, y0, t, method='dopri5', rtol=1e-7, atol=1e-9)
    return t, y

def load_Data(args,with_noise=None):
    dataloader = torch.load(os.path.join(args.datadir, args.data), map_location='cpu')
    t_true = dataloader['t_true']
    y_true = dataloader['y_true']
    t_train = dataloader['t_train']
    y_train = dataloader['y_train']
    t_valid = dataloader['t_valid']
    y_valid = dataloader['y_valid']
    
    print(f'{args.data} Loaded')
    print('Data:', dataloader['description'])

    if with_noise==True:
        y_noise = dataloader['y_noise']
        return t_true, y_true, t_train, y_train, t_valid, y_valid, y_noise
    else:
        return t_true, y_true, t_train, y_train, t_valid, y_valid