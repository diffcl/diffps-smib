from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import platform
import importlib.metadata
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.linalg import solve_continuous_are, solve_continuous_lyapunov
import torch
from torch import nn
import yaml
from diffps.net import NODEC_SMIB

HERE=Path(__file__).resolve().parent
NODEOUT=HERE/'results/node'
PLANTS={'primary':(.2,.1,.5),'light':(.1,.01,1.)}
TRAIN_PM=[.1,.2,.3,.4]
DRIVES={'primary':[.1,.15,.2,.25,.3,.35,.4],'light':[.2,.4,.5,.6,.8]}
Q=np.diag([10.,1.])


def setup(seed=42):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(seed)
    np.random.seed(seed)
    assert not torch.cuda.is_available(), 'CPU launch requires CUDA_VISIBLE_DEVICES empty'


def versions():
    return dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                torch=torch.__version__,torchdiffeq=importlib.metadata.version('torchdiffeq'),
                device='cpu',threads=torch.get_num_threads())


def config():
    d=yaml.safe_load((HERE/'params.yaml').read_text())
    d['lr']=float(d['lr'])
    return SimpleNamespace(**d)


def digest(data):
    h=hashlib.sha256()
    for a in data:
        if isinstance(a,torch.Tensor):a=a.detach().cpu().numpy()
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def write_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=True)+'\n');tmp.replace(path)


class History:
    def __init__(self):self.s={}
    def add_scalar(self,tag,value,step):self.s.setdefault(tag,[]).append(float(value))


class StructuredNODE(NODEC_SMIB):
    def __init__(self,args):
        super().__init__(args)
        self.layer[-1]=nn.Linear(50,1)
    def vector_field(self,yu):
        return torch.cat([yu[...,1:2],self.layer(yu)],dim=-1)
    def forward(self,t,y):
        u=self.u.expand(*y.shape[:-1],1)
        return self.vector_field(torch.cat([y,u],dim=-1))


def make_node(args,structured):
    return StructuredNODE(args) if structured else NODEC_SMIB(args)


def node_matrices(net,delta,pm):
    dtype=next(net.parameters()).dtype
    yu=torch.tensor([delta,0.,pm],dtype=dtype)
    field=net.vector_field if isinstance(net,StructuredNODE) else net.layer
    j=torch.autograd.functional.jacobian(field,yu).detach().cpu().numpy().astype(np.float64)
    return j[:,:2],j[:,2:]


def lin(plant,pm):
    M,D,Pmax=PLANTS[plant] if isinstance(plant,str) else plant
    delta=np.arcsin(pm/Pmax)
    return delta,np.array([[0.,1.],[-Pmax*np.cos(delta)/M,-D/M]],dtype=np.float64),np.array([[0.],[1/M]],dtype=np.float64)


def gain(A,B,R=.1):
    P=solve_continuous_are(A,B,Q,np.array([[R]]))
    return B.T@P/R


def linear_metrics(plant,pm,Ah,Bh,R=.1):
    delta,A,B=lin(plant,pm)
    Ks=gain(A,B,R)
    try:Kh=gain(Ah,Bh,R)
    except (np.linalg.LinAlgError,ValueError) as e:return dict(status='CARE failure',reason=str(e),K_star=Ks.tolist(),K_hat=None)
    Ac=A-B@Kh;poles=np.linalg.eigvals(Ac);ps=np.linalg.eigvals(A-B@Ks)
    stable=bool(poles.real.max()<0)
    J=float(np.trace(solve_continuous_lyapunov(Ac.T,-(Q+R*Kh.T@Kh)))) if stable else float('inf')
    Js=float(np.trace(solve_continuous_lyapunov((A-B@Ks).T,-(Q+R*Ks.T@Ks))))
    rel=lambda a,b:float(np.linalg.norm(a-b)/np.linalg.norm(b))
    zs=np.sort(-ps.real/np.abs(ps));zh=np.sort(-poles.real/np.abs(poles))
    return dict(status='stable' if stable else 'unstable',eps_A=rel(Ah,A),eps_A_phys=rel(Ah[1],A[1]),eps_B=rel(Bh,B),
                eps_K=rel(Kh,Ks),k2_signed=float(Kh[0,1]/Ks[0,1]-1),k2_relative=float(abs(Kh[0,1]/Ks[0,1]-1)),
                dJ=J/Js-1,K_star=Ks.tolist(),K_hat=Kh.tolist(),
                poles=[[float(p.real),float(p.imag)] for p in poles],damping_ratios=zh.tolist(),
                damping_relative_error=rel(zh,zs),max_real_pole=float(poles.real.max()))


def simulate(plant,pm,K,R=.1,amplitude=None,horizon=20.,rtol=1e-10,atol=1e-12):
    M,D,Pmax=PLANTS[plant] if isinstance(plant,str) else plant
    eq=np.array([np.arcsin(pm/Pmax),0.]);T=np.linspace(0,horizon,1000)
    initial=eq.copy() if amplitude is None else eq+np.array([amplitude,0.])
    segments=[(0.,1.,0.,False),(1.,2.,.1,False),(2.,horizon,0.,True)] if amplitude is None else [(0.,horizon,0.,True)]
    allx=[]
    for a,b,dist,ctrl in segments:
        def rhs(t,x):
            u=-(K@(x-eq)).item() if ctrl else 0.
            return [x[1],(pm-Pmax*np.sin(x[0])-D*x[1]+dist+u)/M]
        te=T[(T>=a)&(T<b)] if b<horizon else T[T>=a]
        sol=solve_ivp(rhs,(a,b),initial,method='DOP853',dense_output=True,rtol=rtol,atol=atol)
        if not sol.success:return dict(success=False,reason=sol.message)
        allx.append(sol.sol(te));initial=sol.y[:,-1]
    x=np.concatenate(allx,axis=1);mask=T>=2 if amplitude is None else np.ones(1000,dtype=bool)
    z=x-eq[:,None];u=-(K@z).ravel();u[~mask]=0.
    cost=float(np.trapezoid((np.einsum('it,ij,jt->t',z,Q,z)+R*u*u)[mask],T[mask]))
    return dict(success=True,t=T,x=x,u=u,eq=eq,mask=mask,cost=cost,
                phase_slip=bool(np.max(np.abs(z[0]))>=2*np.pi),terminal_norm=float(np.linalg.norm(z[:,-1])),
                returned=bool(np.linalg.norm(z[:,-1])<1e-3))


def nonlinear_metrics(plant,pm,Kh,Ks,R=.1,amplitude=None):
    h=simulate(plant,pm,Kh,R,amplitude);s=simulate(plant,pm,Ks,R,amplitude)
    if not (h['success'] and s['success']):return dict(simulation='failed',e_c=float('inf'),dJ_nl=float('inf'))
    mask=s['mask'];den=np.linalg.norm(s['x'][:,mask]-s['eq'][:,None],axis=1)
    e=np.linalg.norm(h['x'][:,mask]-s['x'][:,mask],axis=1)/np.maximum(den,1e-300)
    return dict(simulation='success',e_c=float(e.max()),e_c_delta=float(e[0]),e_c_omega=float(e[1]),
                dJ_nl=h['cost']/s['cost']-1,J_nl=h['cost'],J_nl_star=s['cost'],
                phase_slip=h['phase_slip'],reference_phase_slip=s['phase_slip'],returned=h['returned'],
                reference_returned=s['returned'],terminal_norm=h['terminal_norm'])


def control_data(plant,sigma,draw):
    if plant=='primary':
        prefix='data' if sigma==0 else f'noisy_s{sigma}_r{draw}'
        d=[torch.load(HERE/'data'/f'{prefix}_Pm0{k}.pt',map_location='cpu',weights_only=False) for k in range(1,5)]
        return d[0]['t_true'].float(),torch.stack([v['y_true'].float() for v in d]),torch.stack([v.get('y_noise',v['y_true']).float() for v in d])
    t=torch.linspace(0,20,1000);ys=[]
    for pm in TRAIN_PM:
        sol=solve_ivp(lambda _,x:[x[1],(pm-np.sin(x[0])-.01*x[1])/.1],(0,20),[.1,.1],t_eval=t.double().numpy(),method='DOP853',rtol=1e-12,atol=1e-14)
        ys.append(torch.tensor(sol.y.T,dtype=torch.float32))
    clean=torch.stack(ys);g=torch.Generator().manual_seed(5000+draw)
    noise=torch.stack([torch.randn(y.shape,generator=g) for y in clean])
    return t,clean,clean*(1+sigma*noise)

