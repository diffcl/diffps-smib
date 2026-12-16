import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import restart_common as r
import numpy as np
import torch
from types import SimpleNamespace

SOURCES=[r.HERE/'restart_common.py',Path(__file__).resolve(),r.HERE/'common.py']
EPOCHS=2000


def train_job(plant,sigma,draw,seed,structured,arm,epochs=EPOCHS):
    a=r.ARMS[arm];assert a.batch=='full','train_procedure.py trains full-batch procedures only'
    key=r.arm_key(plant,sigma,draw,seed,structured,arm);out=r.assert_inside(r.PROCEDURE_RUNS/key)
    r.c.setup(seed)
    t,clean,obs=r.c.control_data(plant,sigma,draw)
    net=r.c.make_node(r.node_args(plant),structured)
    obj=r.make_objective(a,SimpleNamespace(t=t,obs=obs,clean=clean))
    initial=torch.nn.Parameter(obj.y[:,obj.starts].clone()) if a.estimated else None
    opt=r.make_adam(r.trainables(net,initial),r.LR)
    cfg=dict(plant=plant,sigma=sigma,draw=draw,seed=seed,structured=structured,arm=arm,
             protocol='estimated' if a.estimated else 'measured',epochs=epochs,lr=r.LR,m=a.m,
             starts=[int(x) for x in obj.starts],continuity_weight=a.continuity,
             input_sha256=r.c.digest([t,clean,obs]),source_sha256=r.source_sha(SOURCES))
    if (out/'done.json').exists():
        old=json.loads((out/'done.json').read_text());assert old['config']==cfg,'stale completion cache';print('CACHE',key);return out
    valid_idx=r.draw_validation()
    history={};status='ok';failure=None;t0=time.perf_counter()
    try:
        for epoch in range(epochs):
            with r.numeric_stage(f'base update {epoch+1}'):
                opt.zero_grad()
                data,cont,loss=obj.full(net,initial)
                r.require_finite(loss.item(),'training loss')
                loss.backward();opt.step()
                history.setdefault('data',[]).append(data.item())
                if cont is not None:history.setdefault('continuity',[]).append(cont.item())
                history.setdefault('loss',[]).append(loss.item())
            with r.numeric_stage(f'base validation {epoch+1}'):
                history.setdefault('validation',[]).append(r.require_finite(obj.validation(net,valid_idx),'validation'))
            if (epoch+1)%100==0:print(key,epoch+1,loss.item(),flush=True)
    except r.NumericFailure as e:
        status='numeric_failure';failure=dict(stage=e.stage,cause=e.cause);print('NUMERIC_FAILURE',key,e,flush=True)
    seconds=time.perf_counter()-t0
    out.mkdir(parents=True,exist_ok=True)
    result=dict(config=cfg,status=status,failure=failure,versions=r.c.versions(),code_sha256=r.code_sha256(),valid_idx=valid_idx,seconds=seconds,history=history)
    if status=='ok':
        np.savez_compressed(out/'data.npz',t=t.numpy(),clean=clean.numpy(),observed=obs.numpy())
        if initial is not None:torch.save(initial.detach(),out/'initial_states.pt')
        torch.save(net.state_dict(),out/'model.pt')
        result['checkpoint_sha256']=r.sha_file(out/'model.pt')
    r.write_json(out/'done.json',result)
    print('DONE',key,status,f'{seconds:.1f}s',flush=True)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plant',choices=list(r.c.PLANTS),required=True)
    p.add_argument('--sigma',type=float,required=True)
    p.add_argument('--draw',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--structured',type=int,choices=[0,1],required=True)
    p.add_argument('--procedure',dest='arm',choices=['B','E','Aprime'],required=True)
    a=p.parse_args()
    train_job(a.plant,a.sigma,a.draw,a.seed,a.structured,a.arm)


if __name__=='__main__':main()
