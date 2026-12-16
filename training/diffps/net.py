import torch
import torch.nn as nn
from torchdiffeq import odeint

hlnn = 16

class ODE_SMIB(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.K1 = args.P_m / args.M
        self.K2 = (args.E * args.V_inf) / (args.X * args.M)
        self.K3 = args.D / args.M

    def forward(self, t, y):
        delta = y[..., 0]
        omega = y[..., 1]

        ddelta = omega
        domega = self.K1 - self.K2 * torch.sin(delta) - self.K3 * omega
        return torch.stack([ddelta, domega], dim=-1)
     

class iGPINN_SMIB(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.M_raw = nn.Parameter(torch.tensor(0.0)) 
        self.D_raw = nn.Parameter(torch.tensor(0.0))

        self.T_scale = args.t_final - args.t_init    
        self.delta_scale = 1.0   
        self.omega_scale = 1.0               
        
        self.P_m = args.P_m
        self.E = args.E
        self.V_inf = args.V_inf
        self.X = args.X
        
        self.y0 = torch.tensor([args.delta0, args.omega0])
        self.layer = nn.Sequential(
            nn.Linear(in_features=1, out_features=200), nn.Tanh(),
            nn.Linear(in_features=200, out_features=150), nn.Tanh(),
            nn.Linear(in_features=150, out_features=100), nn.Tanh(),
            nn.Linear(in_features=100, out_features=50), nn.Tanh(),
            nn.Linear(in_features=50, out_features=2)
        )
    
    def forward(self, t):
        if t.dim() == 1:
            t = t.unsqueeze(1)
        return self.layer(t)
    
    def predict(self, t):
        if t.dim() == 1:
            t = t.unsqueeze(1)

        t_star = 2*t / self.T_scale - 1
        y_pred_star = self.forward(t_star)
        delta_star = y_pred_star[:, 0] 
        omega_star = y_pred_star[:, 1] 
        delta = delta_star * self.delta_scale
        omega = omega_star * self.omega_scale

        return torch.stack([delta, omega], dim=-1)

    def physics_params(self):
        M = nn.functional.softplus(self.M_raw) + 1e-6
        D = nn.functional.softplus(self.D_raw)
        return M, D

    def loss_phy(self, t):
        if not t.requires_grad:
            t.requires_grad = True

        t_star = 2*t / self.T_scale - 1
        y_pred_star = self.forward(t_star)
        delta_star = y_pred_star[:, 0] 
        omega_star = y_pred_star[:, 1] 
        delta = delta_star * self.delta_scale
        omega = omega_star * self.omega_scale

        d_delta_star_dt = torch.autograd.grad(
            delta_star, t_star, 
            grad_outputs=torch.ones_like(delta_star), 
            create_graph=True, 
            retain_graph=True
        )[0]
        
        d_omega_star_dt = torch.autograd.grad(
            omega_star, t_star, 
            grad_outputs=torch.ones_like(omega_star), 
            create_graph=True, 
            retain_graph=True
        )[0]

        M, D = self.physics_params()
        K1 = self.P_m / M
        K2 = (self.E * self.V_inf) / (self.X * M)
        K3 = D / M


        res1 = self.delta_scale * 2./self.T_scale * d_delta_star_dt - omega 
        res2 = self.omega_scale * 2./self.T_scale * d_omega_star_dt - (K1 - K2 * torch.sin(delta) - K3 * omega)
        loss_phy = (res1**2).mean() + (res2**2).mean()

        d_res1_dt = torch.autograd.grad(
            res1, t_star, 
            grad_outputs=torch.ones_like(res1), 
            create_graph=True, 
            retain_graph=True
        )[0]
        d_res2_dt = torch.autograd.grad(
            res2, t_star, 
            grad_outputs=torch.ones_like(res2), 
            create_graph=True, 
            retain_graph=True
        )[0]
        loss_phys_grad = (d_res1_dt**2).mean() + (d_res2_dt**2).mean()
        
        
        return loss_phy, loss_phys_grad
        

 
class DP_SMIB(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.M_raw = nn.Parameter(torch.tensor(0.0)) 
        self.D_raw = nn.Parameter(torch.tensor(0.0))

        self.T_scale = args.t_final - args.t_init    
        self.delta_scale = 1.0
        self.omega_scale = 1.0    
               
        self.P_m = args.P_m
        self.E = args.E
        self.V_inf = args.V_inf
        self.X = args.X

        
        self.y0 = torch.tensor([args.delta0, args.omega0])

    def physics_params(self):
        M = nn.functional.softplus(self.M_raw) + 1e-6
        D = nn.functional.softplus(self.D_raw)
        return M, D

    
    def forward(self, t, y):
        if y.dim() == 1:
            y = y.reshape(-1, 2)
        
        delta = y[..., 0]
        omega = y[..., 1]

        M, D = self.physics_params()

        K1 = self.P_m / M
        K2 = (self.E * self.V_inf) / (self.X * M)
        K3 = D / M

        ddelta = omega
        domega = K1 - K2 * torch.sin(delta) - K3 * omega
 
        return torch.stack([ddelta, domega], dim=-1)
    

    def predict(self, t, y0):
        y_pred = odeint(self, y0, t, method='dopri5', rtol=1e-7, atol=1e-9)
        return y_pred    


class NODEC_SMIB(nn.Module):
    def __init__(self,args):
        super().__init__()

        self.P_m = args.P_m
        self.E = args.E
        self.V_inf = args.V_inf
        self.X = args.X

        self.T_scale = args.t_final - args.t_init    
        self.delta_scale = 1.0    
        self.omega_scale = 1.0               
        


        self.layer = nn.Sequential(
            nn.Linear(in_features=3, out_features=200), nn.Tanh(),
            nn.Linear(in_features=200, out_features=150), nn.Tanh(),
            nn.Linear(in_features=150, out_features=100), nn.Tanh(),
            nn.Linear(in_features=100, out_features=50), nn.Tanh(),
            nn.Linear(in_features=50, out_features=2)
        )
    
    def set_control(self, u):
        self.u = u
        if self.u.dim() == 1:
            self.u = self.u.unsqueeze(1)

    def forward(self, t, y0):
        if y0.dim() == 1:
            yu = torch.tensor([*y0, self.u], device=y0.device, dtype=y0.dtype)
        else:
            yu = torch.cat([y0, self.u], dim=1)
        
        return self.layer(yu)

    
    def predict(self, t, y0):
        
        delta_star = y0[..., 0] / self.delta_scale
        omega_star = y0[..., 1] / self.omega_scale
        y0_star = torch.stack([delta_star, omega_star],dim=-1)
        y_star = odeint(self, y0_star, t, method='dopri5', rtol=1e-7, atol=1e-9)
        y_pred = torch.stack([y_star[...,0]*self.delta_scale, y_star[...,1]*self.omega_scale],dim=-1)
        
        return y_pred
  
    
