import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import restart_common as r
import torch


def load_saved(folder,suffix=''):
    job=json.loads((Path(folder)/'done.json').read_text());cfg=job['config']
    r.c.setup(cfg['seed'])
    t,clean,obs=r.c.control_data(cfg['plant'],cfg['sigma'],cfg['draw'])
    assert r.c.digest([t,clean,obs])==cfg['input_sha256'],'input_sha256 mismatch'
    net=r.c.make_node(r.node_args(cfg['plant']),cfg['structured'])
    net.load_state_dict(torch.load(Path(folder)/f'model{suffix}.pt',map_location='cpu',weights_only=True))
    initial=None
    if cfg['protocol']=='estimated':
        initial=torch.nn.Parameter(torch.load(Path(folder)/f'initial_states{suffix}.pt',map_location='cpu',weights_only=True).clone())
    return job,cfg,t,clean,obs,net,initial


def lr_check(job):
    K=job['config']['K'];lr=job['history'].get('lr',[])
    if K<2 or len(lr)!=K:return None
    return {str(k):dict(used=lr[k-1],formula=r.cosine_lr(k,K)) for k in (1,K//2+1,K)}


def failure_criteria(job,folder,failure):
    job['criteria']=dict(gates=dict(finite=False),failure=failure,note='excluded: numerical failure',**{'pass':False})
    r.write_json(folder/'done.json',job);print('EVAL',folder.name,'pass False',failure,flush=True)
    return job['criteria']


def evaluate_folder(folder):
    folder=r.assert_inside(folder);job=json.loads((folder/'done.json').read_text())
    if job['status']!='ok':return failure_criteria(job,folder,job.get('failure') or dict(stage='refine',cause=job['status']))
    t0=time.perf_counter()
    job,cfg,t,clean,obs,net,initial=load_saved(folder)
    arm=job['config']['arm'];obj=r.Objective(r.ARMS[arm],t,obs,clean)
    try:
        final=r.full_loss_value(obj,net,initial,'evaluate_final')
        reference=None
        if (folder/'model_gcref.pt').exists():
            _,_,_,_,_,rnet,rinit=load_saved(folder,'_gcref');reference=r.full_loss_value(obj,rnet,rinit,'evaluate_gcref')
    except r.NumericFailure as e:
        return failure_criteria(job,folder,dict(stage=e.stage,cause=e.cause))
    d1=r.grad_norm(obj,net,initial)
    seconds_eval=time.perf_counter()-t0
    t1=time.perf_counter();pr=r.probe(obj,net,initial);seconds_probe=time.perf_counter()-t1
    out=r.criteria(cfg,arm,obj,final,reference,pr,d1)
    out.update(seconds_eval=seconds_eval,seconds_probe=seconds_probe,lr_check=lr_check(job),
               evaluator_sha256=r.source_sha([r.HERE/'restart_common.py',Path(__file__).resolve()]),code_sha256=r.code_sha256())
    job['criteria']=out;r.write_json(folder/'done.json',job)
    print('EVAL',folder.name,'pass',out['pass'],{k:v for k,v in out['gates'].items()},flush=True)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,required=True)
    evaluate_folder(p.parse_args().folder)


if __name__=='__main__':main()
