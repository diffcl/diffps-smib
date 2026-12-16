LR_PARAM=1e-2
LR_START=1e-3
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torchdiffeq import odeint
from diffps.train import train_NODEC
import common as c


class DPSwing(nn.Module):
    def __init__(self,Pmax):
        super().__init__()
        self.M_raw=nn.Parameter(torch.tensor(0.));self.D_raw=nn.Parameter(torch.tensor(0.))
        self.Pmax=Pmax;self.delta_scale=1.;self.omega_scale=1.
    def physics_params(self):
        return nn.functional.softplus(self.M_raw)+1e-6,nn.functional.softplus(self.D_raw)
    def set_control(self,u):
        self.u=u
    def forward(self,t,y):
        M,D=self.physics_params();u=self.u.reshape(y.shape[:-1])
        return torch.stack([y[...,1],(u-self.Pmax*torch.sin(y[...,0])-D*y[...,1])/M],dim=-1)
    def predict(self,t,y0):
        return odeint(self,y0,t,method='dopri5',rtol=1e-7,atol=1e-9)


def check_jacobian():
    M,D,Pmax=c.PLANTS['primary'];net=DPSwing(Pmax)
    with torch.no_grad():
        net.M_raw.copy_(torch.log(torch.expm1(torch.tensor(M-1e-6))));net.D_raw.copy_(torch.log(torch.expm1(torch.tensor(D))))
    net.double()
    for pm in c.DRIVES['primary']:
        delta,A,B=c.lin('primary',pm);net.set_control(torch.tensor(pm,dtype=torch.float64))
        J=torch.autograd.functional.jacobian(lambda y:net(0,y),torch.tensor([delta,0.],dtype=torch.float64)).numpy()
        assert np.allclose(J,A,rtol=1e-6,atol=1e-9),(pm,J,A)
        net.set_control(torch.tensor(pm+1e-6,dtype=torch.float64))
        Jb=(net(0,torch.tensor([delta,0.],dtype=torch.float64))[1].item()-0.)/1e-6
        assert abs(Jb-B[1,0])<1e-4*abs(B[1,0]),(pm,Jb,B)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sigma',type=float,required=True)
    p.add_argument('--draw',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--protocol',choices=['measured','estimated'],required=True)
    a=p.parse_args();check_jacobian();c.setup(a.seed)
    key=f'primary_s{a.sigma}_r{a.draw}_seed{a.seed}_dp_{a.protocol}'
    out=c.HERE/'results/dp'/key;out.mkdir(parents=True,exist_ok=True)
    t,clean,obs=c.control_data('primary',a.sigma,a.draw)
    args=c.config();args.lr=LR_PARAM;Mt,Dt,Pmax=c.PLANTS['primary']
    cfg=dict(vars(a),model='dp',epochs=2000,lr=LR_PARAM,lr_start=LR_START,m=10 if a.protocol=='measured' else 60,
             continuity_weight=0 if a.protocol=='measured' else 1.,input_sha256=c.digest([t,clean,obs]),
             source_sha256=c.digest([np.frombuffer(Path(__file__).read_bytes()+(c.HERE/'common.py').read_bytes(),dtype=np.uint8)]))
    if (out/'done.json').exists():
        old=json.loads((out/'done.json').read_text());assert old['config']==cfg,'stale completion cache';print('CACHE',key);return
    np.savez_compressed(out/'data.npz',t=t.numpy(),clean=clean.numpy(),observed=obs.numpy())
    net=DPSwing(Pmax);history=c.History();t0=time.perf_counter()
    y=obs[:,:500];tv=t[500:].repeat(4,1);yv=obs[:,500:]
    if a.protocol=='measured':
        net,_=train_NODEC(net,t[:500].repeat(4,1),y,tv,yv,args,torch.tensor(c.TRAIN_PM),history)
    else:
        starts=torch.arange(0,441,55);n=len(starts)
        target=torch.stack([y[:,starts+j] for j in range(60)])
        initial=torch.nn.Parameter(y[:,starts].clone())
        opt=torch.optim.Adam([{'params':net.parameters(),'lr':LR_PARAM},{'params':[initial],'lr':LR_START}])
        u=torch.tensor(c.TRAIN_PM).repeat_interleave(n)
        valid_idx=int(np.random.choice(np.arange(4),1,replace=False).item())
        for epoch in range(2000):
            opt.zero_grad()
            net.set_control(u)
            pred=odeint(net,initial.reshape(-1,2),t[:60],rtol=1e-7,atol=1e-9).reshape(60,4,n,2)
            data_loss=(pred-target).square().mean()
            continuity=(pred[55,:,:-1]-initial[:,1:]).square().mean()
            loss=data_loss+continuity
            if not torch.isfinite(loss):raise RuntimeError('nonfinite training loss')
            loss.backward();opt.step()
            history.add_scalar('data',data_loss.item(),epoch)
            history.add_scalar('continuity',continuity.item(),epoch)
            with torch.no_grad():
                net.set_control(torch.tensor(c.TRAIN_PM[valid_idx]))
                valid=net.predict(t[500:],yv[valid_idx,0])
                history.add_scalar('validation',(valid-yv[valid_idx]).square().mean().item(),epoch)
                Mh,Dh=net.physics_params()
                history.add_scalar('M',Mh.item(),epoch);history.add_scalar('D',Dh.item(),epoch)
            if (epoch+1)%100==0:print(key,epoch+1,loss.item(),Mh.item(),Dh.item(),flush=True)
        torch.save(initial.detach(),out/'initial_states.pt')
    torch.save(net.state_dict(),out/'model.pt')
    Mh,Dh=(float(v) for v in net.physics_params());rows=[]
    for pm in c.DRIVES['primary']+[Pmax*np.sin(np.deg2rad(70))]:
        delta,_,_=c.lin('primary',pm);_,Ah,Bh=c.lin((Mh,Dh,Pmax),pm)
        row=dict(Pm=float(pm),A_hat=Ah.tolist(),B_hat=Bh.tolist(),**c.linear_metrics('primary',pm,Ah,Bh))
        if row['K_hat'] is not None:row.update(c.nonlinear_metrics('primary',pm,np.array(row['K_hat']),np.array(row['K_star'])))
        rows.append(row)
    c.write_json(out/'done.json',dict(config=cfg,versions=c.versions(),seconds=time.perf_counter()-t0,
                                    M_hat=Mh,D_hat=Dh,M_error=Mh/Mt-1,D_error=Dh/Dt-1,
                                    checkpoint_sha256=c.digest([np.frombuffer((out/'model.pt').read_bytes(),dtype=np.uint8)]),
                                    history=history.s,rows=rows))
    print('DONE',key,Mh,Dh,flush=True)

if __name__=='__main__':main()
