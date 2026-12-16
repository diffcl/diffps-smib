import json
import os
from pathlib import Path
import sys

os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import torch
from torchdiffeq import odeint

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import common as c

WINDOWS=[('A_MS10_random',10,np.arange(0,490)),
         ('Aprime_MS10_fixed',10,np.arange(0,487,9)),
         ('B_MS60_fixed',60,np.arange(0,441,55))]
CELLS=[('primary',.05,d) for d in range(1,6)]+[('light',.05,d) for d in range(1,4)]


class TrueField(torch.nn.Module):
    def __init__(self,plant,pm):
        super().__init__();self.M,self.D,self.Pmax=c.PLANTS[plant];self.pm=pm
    def forward(self,t,y):
        return torch.stack([y[:,1],(self.pm-self.Pmax*torch.sin(y[:,0])-self.D*y[:,1])/self.M],dim=1)


def window_loss(plant,t,start_states,targets,m,starts,dtype,rtol,atol):
    n=len(starts)
    y0=start_states[:,starts].reshape(-1,2).to(dtype)
    pm=torch.tensor(c.TRAIN_PM,dtype=dtype).repeat_interleave(n)
    target=torch.stack([targets[:,starts+j] for j in range(m)]).reshape(m,-1,2).to(dtype)
    pred=odeint(TrueField(plant,pm),y0,t[:m].to(dtype),method='dopri5',rtol=rtol,atol=atol)
    return float((pred-target).square().mean())


def main():
    c.setup(42)
    rows=[]
    for plant,sigma,draw in CELLS:
        t,clean,obs=c.control_data(plant,sigma,draw)
        sha=c.digest([t,clean,obs])
        y=obs[:,:500];yc=clean[:,:500]
        for name,m,starts in WINDOWS:
            index=np.stack([starts+j for j in range(m)])
            floor=float(((obs-clean)[:,:500][:,index]**2).mean())
            f32=window_loss(plant,t,y,y,m,starts,torch.float32,1e-7,1e-9)
            f64=window_loss(plant,t,y.double(),y.double(),m,starts,torch.float64,1e-10,1e-12)
            gate=window_loss(plant,t,yc.double(),yc.double(),m,starts,torch.float64,1e-10,1e-12)
            rows.append(dict(plant=plant,sigma=sigma,draw=draw,window=name,m=m,n_starts=len(starts),input_sha256=sha,
                             noise_floor=floor,clean_field_data_f32=f32,clean_field_data_f64=f64,
                             expected_ratio_f32=f32/floor,expected_ratio_f64=f64/floor,
                             f32_f64_relative=abs(f32-f64)/f64,clean_start_gate_over_floor=gate/floor))
            print(plant,draw,name,'ratio',round(f32/floor,4),'f64',round(f64/floor,4),'gate',f'{gate/floor:.1e}',flush=True)
    out=dict(note='Forward only. Expected MS data ratio of the true plant from noisy measured starts.',
             loss='train_NODEC compute_loss_data: dopri5 rtol 1e-7 atol 1e-9 float32, MSE over [m, windows, 2] including j=0',
             floor='mean((observed-clean)^2) over the same target samples and multiplicity',
             order='one batched odeint call, trajectory-major (trajectory i, start s)',
             source_sha256=c.digest([np.frombuffer(Path(__file__).read_bytes(),dtype=np.uint8)]),
             versions=c.versions(),rows=rows)
    (HERE/'results/checks').mkdir(parents=True,exist_ok=True)
    (HERE/'results/checks/expected_ms_data_ratio.json').write_text(json.dumps(out,indent=2)+'\n')
    print('WROTE results/checks/expected_ms_data_ratio.json rows',len(rows))


if __name__=='__main__':main()
