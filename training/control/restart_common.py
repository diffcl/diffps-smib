import collections
import contextlib
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import torch
from torchdiffeq import odeint

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import common as c

RESULTS=HERE/'results'
NODE_RUNS=RESULTS/'node'
PROCEDURE_RUNS=RESULTS/'procedures'
CHECKS=RESULTS/'checks'
RTOL,ATOL=1e-7,1e-9
LR=1e-3
PROBE_LR,PROBE_STEPS=1e-4,100
GC_WINDOW=100
THRESH=dict(es_data=1.2,es_continuity=.5,ms_factor=1.2,gc=.01,gd=.01)

Arm=collections.namedtuple('Arm','name estimated m starts continuity batch')
ARMS={'A':Arm('A',False,10,None,0.,'minibatch'),
      'Aprime':Arm('Aprime',False,10,np.arange(0,487,9),0.,'full'),
      'B':Arm('B',False,60,np.arange(0,441,55),0.,'full'),
      'C':Arm('C',True,60,np.arange(0,441,55),1.,'full'),
      'E':Arm('E',True,60,np.arange(0,441,55),0.,'full')}
MS_EVAL_STARTS=np.arange(0,490)
EXPECTED_WINDOW={'A':'A_MS10_random','Aprime':'Aprime_MS10_fixed','B':'B_MS60_fixed'}


class NonFinite(RuntimeError):
    pass


class NumericFailure(RuntimeError):

    def __init__(self,stage,cause):
        super().__init__(f'{stage}: {cause}');self.stage=stage;self.cause=cause


NUMERIC_ASSERTS=('underflow in dt','non-finite values in state','max_num_steps exceeded')


@contextlib.contextmanager
def numeric_stage(stage):
    try:
        yield
    except NumericFailure:
        raise
    except NonFinite as e:
        raise NumericFailure(stage,f'NonFinite: {e}') from e
    except AssertionError as e:
        if str(e).startswith(NUMERIC_ASSERTS):raise NumericFailure(stage,f'AssertionError: {e}') from e
        raise


def require_finite(value,what):
    if not math.isfinite(value):raise NonFinite(f'{what} = {value}')
    return value


class OutsideWrite(PermissionError):
    pass


def assert_inside(path):
    resolved=Path(path).resolve()
    if not resolved.is_relative_to(RESULTS.resolve()):raise OutsideWrite(f'write outside control/results refused: {path} -> {resolved}')
    return resolved


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha_tensors(tensors):
    return c.digest([t.detach().contiguous() for t in tensors])


def write_json(path,data):
    c.write_json(assert_inside(path),data)


def source_sha(paths):
    return c.digest([np.frombuffer(b''.join(Path(p).read_bytes() for p in paths),dtype=np.uint8)])


CODE_FILES=['restart.py','evaluate.py','restart_common.py','train_procedure.py','common.py','train_node.py']


def code_sha256():
    return {f:sha_file(HERE/f) for f in CODE_FILES}


def existing_arm(cfg):
    if 'arm' in cfg:return cfg['arm']
    return 'C' if cfg['protocol']=='estimated' else 'A'


def arm_key(plant,sigma,draw,seed,structured,arm):
    return f'{plant}_s{sigma}_r{draw}_seed{seed}_struct{structured}_arm{arm}'


def source_folder(key):
    folder=(PROCEDURE_RUNS if '_arm' in key else NODE_RUNS)/key
    assert (folder/'done.json').exists(),f'missing {folder}'
    return folder


def node_args(plant):
    args=c.config();args.M,args.D,Pmax=c.PLANTS[plant];args.E=Pmax;args.X=args.V_inf=1.
    return args


def load_run(folder,check_input=True):
    job=json.loads((Path(folder)/'done.json').read_text());cfg=job['config']
    c.setup(cfg['seed'])
    t,clean,obs=c.control_data(cfg['plant'],cfg['sigma'],cfg['draw'])
    if check_input:assert c.digest([t,clean,obs])==cfg['input_sha256'],'input_sha256 mismatch'
    net=c.make_node(node_args(cfg['plant']),cfg['structured'])
    net.load_state_dict(torch.load(Path(folder)/'model.pt',map_location='cpu',weights_only=True))
    initial=None
    if cfg['protocol']=='estimated':
        initial=torch.nn.Parameter(torch.load(Path(folder)/'initial_states.pt',map_location='cpu',weights_only=True).clone())
    return SimpleNamespace(job=job,cfg=cfg,t=t,clean=clean,obs=obs,net=net,initial=initial)


def draw_validation():
    return int(np.random.choice(np.arange(4),1,replace=False).item())


def trainables(net,initial):
    return [*net.parameters()]+([initial] if initial is not None else [])


def state_tensors(net,initial):
    sd=net.state_dict()
    return [sd[k] for k in sd]+([initial.detach()] if initial is not None else [])


def snapshot(net,initial):
    return (copy.deepcopy(net.state_dict()),None if initial is None else initial.detach().clone())


def restore(net,initial,snap):
    net.load_state_dict(snap[0])
    if initial is not None:
        with torch.no_grad():initial.copy_(snap[1])


def save_state(folder,net,initial,suffix=''):
    folder=assert_inside(folder);folder.mkdir(parents=True,exist_ok=True)
    torch.save(net.state_dict(),folder/f'model{suffix}.pt')
    if initial is not None:torch.save(initial.detach(),folder/f'initial_states{suffix}.pt')


class Objective:

    def __init__(self,arm,t,obs,clean):
        self.arm=arm;self.t=t;self.y=obs[:,:500]
        starts=MS_EVAL_STARTS if arm.starts is None else arm.starts
        self.starts=torch.as_tensor(starts,dtype=torch.int64);self.n=len(starts)
        self.target=torch.stack([self.y[:,self.starts+j] for j in range(arm.m)])
        self.u=torch.tensor(c.TRAIN_PM).repeat_interleave(self.n)
        self.link=int(starts[1]-starts[0])
        index=np.stack([starts+j for j in range(arm.m)])
        self.floor=float(((obs.numpy()-clean.numpy())[:,index]**2).mean())
        self.t_train=t[:500].repeat(4,1);self.u_train=torch.tensor(c.TRAIN_PM)

    def windows(self):
        return 4*self.n

    def full(self,net,initial):
        a=self.arm;m=a.m
        net.set_control(self.u)
        y0=initial.reshape(-1,2) if a.estimated else self.y[:,self.starts].reshape(-1,2)
        pred=odeint(net,y0,self.t[:m],rtol=RTOL,atol=ATOL).reshape(m,4,self.n,2)
        data=(pred-self.target).square().mean()
        if not a.estimated:return data,None,data
        continuity=(pred[self.link,:,:-1]-initial[:,1:]).square().mean()
        if a.continuity==0:total=data
        elif a.continuity==1:total=data+continuity
        else:total=data+a.continuity*continuity
        return data,continuity,total

    def minibatch(self,net):
        nsteps=self.t_train.shape[1];mstep=10;size=100
        s=torch.from_numpy(np.random.choice(np.arange(nsteps-mstep,dtype=np.int64),size,replace=False))
        i_trajectory=torch.from_numpy(np.random.choice(np.arange(4),size,replace=True))
        batch_y=torch.stack([self.y[i_trajectory,s+i] for i in range(mstep)],dim=0)
        batch_t=self.t_train[0,:mstep]
        net.set_control(self.u_train[i_trajectory])
        if not batch_t.requires_grad:batch_t.requires_grad=True
        y0=batch_y[0]
        y0_star=torch.stack([y0[...,0]/net.delta_scale,y0[...,1]/net.omega_scale],dim=1)
        y_star=odeint(net,y0_star,batch_t,method='dopri5',rtol=RTOL,atol=ATOL)
        y_pred=torch.stack([y_star[...,0]*net.delta_scale,y_star[...,1]*net.omega_scale],dim=2)
        return torch.nn.functional.mse_loss(y_pred,batch_y),(s,i_trajectory)

    def validation(self,net,valid_idx):
        with torch.no_grad():
            net.set_control(torch.tensor(c.TRAIN_PM[valid_idx]))
            yv=self.obs_valid[valid_idx]
            return float((net.predict(self.t[500:],yv[0])-yv).square().mean())


def make_objective(arm,run):
    obj=Objective(arm,run.t,run.obs,run.clean);obj.obs_valid=run.obs[:,500:]
    return obj


def make_adam(params,lr):
    return torch.optim.Adam(params,lr=lr)


def adam_cosine(params,K):
    opt=make_adam(params,LR)
    return opt,torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=K,eta_min=0)


def cosine_lr(k,K):
    return LR*(1+math.cos(math.pi*(k-1)/K))/2


def adam_refine(net,initial,obj,K,valid_idx,history,keep_at):
    params=trainables(net,initial)
    opt,sched=adam_cosine(params,K)
    kept=None
    for k in range(1,K+1):
        with numeric_stage(f'refine_adam update {k}'):
            opt.zero_grad()
            lr_used=opt.param_groups[0]['lr']
            if obj.arm.batch=='minibatch':
                loss,_=obj.minibatch(net);parts=dict(data=loss)
            else:
                data,cont,loss=obj.full(net,initial);parts=dict(data=data)
                if cont is not None:parts['continuity']=cont
            require_finite(loss.item(),'loss')
            loss.backward()
            opt.step();sched.step()
            history.setdefault('lr',[]).append(lr_used)
            history.setdefault('loss',[]).append(loss.item())
            for n,v in parts.items():history.setdefault(n,[]).append(v.item())
        with numeric_stage(f'refine_validation update {k}'):
            history.setdefault('validation',[]).append(require_finite(obj.validation(net,valid_idx),'validation'))
        if k==keep_at:kept=snapshot(net,initial)
    return kept


def full_loss_value(obj,net,initial,stage='evaluate'):
    with numeric_stage(stage),torch.no_grad():
        data,cont,total=obj.full(net,initial)
        out=dict(data=data.item(),continuity=None if cont is None else cont.item(),total=total.item())
        for k,v in out.items():
            if v is not None:require_finite(v,k)
    return out


def grad_norm(obj,net,initial):
    params=trainables(net,initial)
    try:
        with numeric_stage('d1'):
            total=obj.full(net,initial)[2]
            grads=torch.autograd.grad(total,params,allow_unused=True)
            value=float(torch.sqrt(sum((g.double()**2).sum() for g in grads if g is not None)))
    except NumericFailure as e:
        return dict(value=None,status='numeric_failure',cause=str(e))
    if not math.isfinite(value):return dict(value=None,status='nonfinite',cause=repr(value))
    return dict(value=value,status='ok')


def probe(obj,net,initial):
    net=copy.deepcopy(net);initial=None if initial is None else torch.nn.Parameter(initial.detach().clone())
    params=trainables(net,initial);opt=make_adam(params,PROBE_LR)
    values=[]
    try:
        for j in range(PROBE_STEPS):
            with numeric_stage(f'probe step {j}'):
                opt.zero_grad()
                total=obj.full(net,initial)[2];v=total.item();values.append(v)
                require_finite(v,'probe loss')
                total.backward();opt.step()
        with numeric_stage(f'probe final state'),torch.no_grad():
            v=obj.full(net,initial)[2].item();values.append(v);require_finite(v,'probe loss')
    except NumericFailure as e:
        return dict(status='unevaluable',stage=e.stage,cause=e.cause,values=values,r_probe=None)
    return dict(status='ok',values=values,r_probe=(values[0]-min(values))/values[0])


def expected_ms(plant,draw,arm):
    rows=json.loads((CHECKS/'expected_ms_data_ratio.json').read_text())['rows']
    row=[r for r in rows if r['plant']==plant and r['draw']==draw and r['window']==EXPECTED_WINDOW[arm]]
    assert len(row)==1;return row[0]


def criteria(cfg,arm_name,obj,final,reference,probe_result,d1):
    arm=ARMS[arm_name];floor=obj.floor
    out=dict(arm=arm_name,noise_floor=floor,saved=final,reference=reference,probe=probe_result,
             d1=d1['value'],d1_status=d1['status'],gates={},reports={})
    values=[final['total'],*(probe_result['values'] if probe_result else [])]+([reference['total']] if reference else [])
    finite=all(math.isfinite(v) for v in values) and (probe_result is None or probe_result['status']=='ok')
    out['data_ratio']=final['data']/floor if floor>0 else None
    out['continuity_ratio']=None if final['continuity'] is None or floor==0 else final['continuity']/floor
    gc=None if reference is None else (reference['total']-final['total'])/final['total']
    out['gc']=gc
    gates=out['gates'];reports=out['reports']
    gates['finite']=finite
    if gc is not None:gates['G-c']=gc<=THRESH['gc']
    else:gates['G-c']='missing'
    gates['G-d']='unevaluable' if probe_result is None or probe_result['status']!='ok' else probe_result['r_probe']<=THRESH['gd']
    if arm.estimated:
        ga=out['data_ratio']<=THRESH['es_data'];gb=None if out['continuity_ratio'] is None else out['continuity_ratio']<=THRESH['es_continuity']
        if arm_name=='C':gates['G-a']=ga;gates['G-b']=gb
        elif arm_name=='E':gates['G-a']=ga;reports['G-b']=gb
        else:reports['G-a']=ga;reports['G-b']=gb
    elif cfg['sigma']>0:
        e=expected_ms(cfg['plant'],cfg['draw'],arm_name)
        out['expected_data']=e['clean_field_data_f32'];gates['G-a']=final['data']<=THRESH['ms_factor']*e['clean_field_data_f32']
    out['pass']=bool(finite and gates['G-d'] is True and gates['G-c'] is True
                     and all(v is True for k,v in gates.items() if k in ('G-a','G-b')))
    return out
