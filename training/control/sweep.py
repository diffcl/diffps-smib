import numpy as np
import common as c


def sweep_case(plant,pm,Ah,Bh,provenance):
    rows=[]
    for R in [1.,10.,100.,1000.]:
        r=c.linear_metrics(plant,pm,Ah,Bh,R)
        for fraction in [None,.1,.5,.9,1.1]:
            amplitude=None if fraction is None else fraction*(np.pi-2*np.arcsin(pm/c.PLANTS[plant][2]))
            row=dict(**provenance,plant=plant,Pm=pm,R=R,protocol='pulse' if fraction is None else 'initial-angle',fraction=fraction,amplitude=amplitude,**r)
            if r['K_hat'] is not None:row.update(c.nonlinear_metrics(plant,pm,np.array(r['K_hat']),np.array(r['K_star']),R,amplitude))
            rows.append(row)
    return rows
