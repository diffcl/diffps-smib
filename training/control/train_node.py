import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from torchdiffeq import odeint
from diffps.train import train_NODEC
import common as c


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plant',choices=c.PLANTS,required=True)
    p.add_argument('--sigma',type=float,required=True)
    p.add_argument('--draw',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--structured',type=int,choices=[0,1],required=True)
    p.add_argument('--protocol',choices=['measured','estimated'],required=True)
    a=p.parse_args();c.setup(a.seed)
    key=f'{a.plant}_s{a.sigma}_r{a.draw}_seed{a.seed}_struct{a.structured}_{a.protocol}'
    out=c.NODEOUT/key;out.mkdir(parents=True,exist_ok=True)
    t,clean,obs=c.control_data(a.plant,a.sigma,a.draw)
    args=c.config();args.M,args.D,Pmax=c.PLANTS[a.plant];args.E=Pmax;args.X=args.V_inf=1.
    cfg=dict(vars(a),epochs=2000,lr=.001,m=10 if a.protocol=='measured' else 60,
             continuity_weight=0 if a.protocol=='measured' else 1.,input_sha256=c.digest([t,clean,obs]),
             source_sha256=c.digest([np.frombuffer(Path(__file__).read_bytes()+(c.HERE/'common.py').read_bytes(),dtype=np.uint8)]))
    if (out/'done.json').exists():
        old=json.loads((out/'done.json').read_text());assert old['config']==cfg,'stale completion cache';print('CACHE',key);return
    np.savez_compressed(out/'data.npz',t=t.numpy(),clean=clean.numpy(),observed=obs.numpy())
    net=c.make_node(args,a.structured);history=c.History();t0=time.perf_counter()
    y=obs[:,:500];tv=t[500:].repeat(4,1);yv=obs[:,500:]
    if a.protocol=='measured':
        net,_=train_NODEC(net,t[:500].repeat(4,1),y,tv,yv,args,torch.tensor(c.TRAIN_PM),history)
    else:
        starts=torch.arange(0,441,55);n=len(starts)
        target=torch.stack([y[:,starts+j] for j in range(60)])
        initial=torch.nn.Parameter(y[:,starts].clone())
        opt=torch.optim.Adam([*net.parameters(),initial],lr=.001)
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
            if (epoch+1)%100==0:print(key,epoch+1,loss.item(),flush=True)
        torch.save(initial.detach(),out/'initial_states.pt')
    torch.save(net.state_dict(),out/'model.pt')
    net.eval();rows=[]
    for pm in c.DRIVES[a.plant]+[c.PLANTS[a.plant][2]*np.sin(np.deg2rad(70))]:
        delta,_,_=c.lin(a.plant,pm);Ah,Bh=c.node_matrices(net,delta,pm)
        row=dict(Pm=float(pm),A_hat=Ah.tolist(),B_hat=Bh.tolist(),**c.linear_metrics(a.plant,pm,Ah,Bh))
        if row['K_hat'] is not None:row.update(c.nonlinear_metrics(a.plant,pm,np.array(row['K_hat']),np.array(row['K_star'])))
        rows.append(row)
    c.write_json(out/'done.json',dict(config=cfg,versions=c.versions(),seconds=time.perf_counter()-t0,
                                    checkpoint_sha256=c.digest([np.frombuffer((out/'model.pt').read_bytes(),dtype=np.uint8)]),
                                    history=history.s,rows=rows))
    print('DONE',key,flush=True)

if __name__=='__main__':main()
