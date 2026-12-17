import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from scipy.linalg import solve_continuous_are
import common as c

NOMINAL={'primary':.25,'light':.5}
RATIOS=[0.,.02,.10]
WEIGHTS=[.1,1000.]
Q3=np.diag([10.,1.,0.])


def t_ol(plant,pm):
    M,D,Pmax=c.PLANTS[plant]
    k=np.sqrt(Pmax**2-pm**2)/M
    return float(2*np.pi/np.sqrt(k-(D/(2*M))**2))


def augment(A,B,Ta):
    A3=np.zeros((3,3));A3[:2,:2]=A;A3[:2,2:]=B;A3[2,2]=-1/Ta
    return A3,np.array([[0.],[0.],[1/Ta]])


def gain3(A,B,R):
    P=solve_continuous_are(A,B,Q3,np.array([[R]]))
    return B.T@P/R


def eps_K(plant,pm,Ah,Bh,ratio,R):
    if ratio==0:return c.linear_metrics(plant,pm,Ah,Bh,R)['eps_K']
    Ta=ratio*t_ol(plant,pm);_,A,B=c.lin(plant,pm)
    Ks=gain3(*augment(A,B,Ta),R);Kh=gain3(*augment(Ah,Bh,Ta),R)
    return float(np.linalg.norm(Kh-Ks)/np.linalg.norm(Ks))


def actuator_folder(folder):
    m=json.loads((Path(folder)/'metrics.json').read_text());cfg=m['config'];plant=cfg['plant'];pm=NOMINAL[plant]
    row=[x for x in m['rows'] if x['Pm']==pm][0];Ah,Bh=np.array(row['A_hat']),np.array(row['B_hat'])
    rows=[dict(ratio=ratio,R=R,Ta=ratio*t_ol(plant,pm),eps_K=eps_K(plant,pm,Ah,Bh,ratio,R)) for ratio in RATIOS for R in WEIGHTS]
    out=dict(job=m['job'],config=cfg,Pm=pm,rows=rows)
    c.write_json(Path(folder)/'actuator.json',out)
    print('ACTUATOR',m['job'],flush=True)
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    actuator_folder(p.parse_args().folder)


if __name__=='__main__':main()
