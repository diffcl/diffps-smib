import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import restart_common as r

SOURCES=[r.HERE/'restart_common.py',Path(__file__).resolve(),r.HERE/'common.py',r.HERE/'train_node.py']
CANDIDATE='K1000'
K=1000
RESTART_RUNS=r.RESULTS/'restart'


def refine_job(key):
    out=r.assert_inside(RESTART_RUNS/CANDIDATE/key)
    src=r.source_folder(key);run=r.load_run(src);cfg=run.cfg
    original_sha=r.sha_file(src/'model.pt')
    assert original_sha==run.job['checkpoint_sha256'],'original model.pt does not match checkpoint_sha256'
    arm=r.existing_arm(cfg);obj=r.make_objective(r.ARMS[arm],run)
    config=dict(candidate=CANDIDATE,K=K,lr_schedule=f'Adam(new state) CosineAnnealingLR {r.LR}->0, T_max=K',arm=arm,
                **{k:cfg[k] for k in ['plant','sigma','draw','seed','structured','protocol','input_sha256']},
                source_folder=str(src.relative_to(r.HERE)),source_checkpoint_sha256=original_sha,
                source_sha256=r.source_sha(SOURCES))
    if (out/'done.json').exists():
        old=json.loads((out/'done.json').read_text());assert old['config']==config,'stale completion cache';print('CACHE',out);return out
    valid_idx=r.draw_validation()
    history={};status='ok';failure=None;reference=None;reference_kind=None
    keep_at=K-r.GC_WINDOW
    t0=time.perf_counter()
    try:
        reference=r.adam_refine(run.net,run.initial,obj,K,valid_idx,history,keep_at)
        reference_kind=f'after Adam update {keep_at}'
    except r.NumericFailure as e:
        status='numeric_failure';failure=dict(stage=e.stage,cause=e.cause);print('NUMERIC_FAILURE',key,e,flush=True)
    seconds=time.perf_counter()-t0
    out.mkdir(parents=True,exist_ok=True)
    result=dict(config=config,status=status,failure=failure,versions=r.c.versions(),code_sha256=r.code_sha256(),valid_idx=valid_idx,seconds_refine=seconds,
                history=history,keep_at=keep_at,gc_reference=reference_kind)
    if status=='ok':
        r.save_state(out,run.net,run.initial)
        result['checkpoint_sha256']=r.sha_file(out/'model.pt')
        result['state_sha256']=r.sha_tensors(r.state_tensors(run.net,run.initial))
        if reference is not None:
            r.restore(run.net,run.initial,reference);r.save_state(out,run.net,run.initial,suffix='_gcref')
    r.write_json(out/'done.json',result)
    print('DONE',key,CANDIDATE,K,status,f'{seconds:.1f}s',flush=True)
    return out


def failure_row(key,base):
    out=r.assert_inside(RESTART_RUNS/CANDIDATE/key);out.mkdir(parents=True,exist_ok=True)
    cfg=base['config']
    row=dict(config=dict(candidate=CANDIDATE,K=K,arm=r.existing_arm(cfg),
                         **{k:cfg[k] for k in ['plant','sigma','draw','seed','structured','protocol','input_sha256']},
                         source_folder=str(r.source_folder(key).relative_to(r.HERE))),
             status='numeric_failure',failure=dict(stage=base['failure']['stage'],cause=base['failure']['cause']),
             note='base training ended in a numerical failure; no refinement',
             versions=r.c.versions(),code_sha256=r.code_sha256(),seconds_refine=None,history={})
    r.write_json(out/'done.json',row);print('BASE_FAILURE',key,row['failure'],flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--job',required=True)
    key=p.parse_args().job
    base=json.loads((r.source_folder(key)/'done.json').read_text())
    if base.get('status','ok')=='ok':refine_job(key)
    else:failure_row(key,base)


if __name__=='__main__':main()
