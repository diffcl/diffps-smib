import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import restart_common as r
import evaluate
import numpy as np

c=r.c
import sweep
SOURCES=[r.HERE/'metrics.py',r.HERE/'restart_common.py',r.HERE/'evaluate.py',r.HERE/'common.py',r.HERE/'train_node.py',r.HERE/'sweep.py']


def rows_for(plant,net):
    net.eval();rows=[]
    for pm in c.DRIVES[plant]+[c.PLANTS[plant][2]*np.sin(np.deg2rad(70))]:
        delta,_,_=c.lin(plant,pm);Ah,Bh=c.node_matrices(net,delta,pm)
        row=dict(Pm=float(pm),A_hat=Ah.tolist(),B_hat=Bh.tolist(),**c.linear_metrics(plant,pm,Ah,Bh))
        if row['K_hat'] is not None:row.update(c.nonlinear_metrics(plant,pm,np.array(row['K_hat']),np.array(row['K_star'])))
        rows.append(row)
    return rows


def control_for(cfg,rows,source):
    out=[]
    for x in rows:
        out+=sweep.sweep_case(cfg['plant'],x['Pm'],np.array(x['A_hat']),np.array(x['B_hat']),dict(model='structured' if cfg['structured'] else 'node',
                           seed=cfg['seed'],draw=cfg['draw'],sigma=cfg['sigma'],training_protocol=cfg['protocol'],source=source))
    return out


def jsonable(x):
    return json.loads(json.dumps(x,allow_nan=True))


def refined(folder):
    folder=r.assert_inside(folder);job=json.loads((folder/'done.json').read_text())
    if job['status']!='ok':print('SKIP',folder.name,job['status'],flush=True);return None
    t0=time.perf_counter()
    job,cfg,t,clean,obs,net,initial=evaluate.load_saved(folder)
    rows=jsonable(rows_for(cfg['plant'],net))
    control=jsonable(control_for(cfg,rows,str((folder/'done.json').relative_to(r.HERE))))
    result=dict(job=folder.name,config={k:cfg[k] for k in ['plant','sigma','draw','seed','structured','protocol','candidate','K']},
                checkpoint_sha256=r.sha_file(folder/'model.pt'),rows=rows,control=control,
                seconds=time.perf_counter()-t0,versions=c.versions(),metrics_sha256=r.source_sha(SOURCES))
    assert result['checkpoint_sha256']==job['checkpoint_sha256'],'refined model.pt does not match done.json'
    r.write_json(folder/'metrics.json',result)
    print('METRICS',folder.name,len(rows),len(control),flush=True)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    refined(p.parse_args().folder)


if __name__=='__main__':main()
