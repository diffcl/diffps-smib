import copy
import torch
import numpy as np

from torchdiffeq import odeint
from .config import DEVICE
 

def train_iGPINN(net, t_train, y_train, t_valid, y_valid, args, writer):
    net = net.to(DEVICE)
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(net.parameters(),lr=args.lr)
    
    tloss_min = float('inf')
    vloss_min = float('inf')
    best_epoch = 0
    best_model = copy.deepcopy(net.state_dict())

    t_col = torch.rand(args.n_colloc, device=DEVICE, requires_grad=False) * (t_train.max() - t_train.min())


    idx = torch.randperm(t_train.shape[0])[:args.n_data]
    y_data = y_train[idx,:]
    t_data = t_train[idx].to(DEVICE)
    def compute_loss_data(t_data,y_data):
            
        if not t_data.requires_grad:
            t_data.requires_grad = True

        t_star = 2*t_data/net.T_scale - 1
        y_star = net(t_star)
        y_pred = torch.stack([y_star[:,0]*net.delta_scale, y_star[:,1]*net.omega_scale],dim=1)

        loss_data = criterion(y_pred, y_data)
        return loss_data
        
    epochs = args.epoch_p

    for epoch in range(epochs):
        optimizer.zero_grad()
        
        loss_data = compute_loss_data(t_data,y_data)
        
        loss_phy, loss_phys_grad = net.loss_phy(t_col)

        t0 = torch.zeros(1, device=DEVICE, requires_grad=True)
        t0_star = 2*t0/net.T_scale - 1
        y0 = net(t0_star).reshape(-1,)
        loss_ic = (y0[0]*net.delta_scale - args.delta0)**2 + (y0[1]*net.omega_scale - args.omega0)**2

        loss = loss_phy + args.lambda_grad*loss_phys_grad + args.lambda_ic*loss_ic + args.lambda_data*loss_data
        loss.backward()

        optimizer.step()

        writer.add_scalar('iGPINN/Loss/train', loss.item(), epoch + 1)
        M, D = net.physics_params()
        writer.add_scalar('iGPINN/M', M.item(), epoch + 1)
        writer.add_scalar('iGPINN/D', D.item(), epoch + 1)
        
        net.eval()
        with torch.no_grad():
            y_pred_valid = net.predict(t_valid)
            loss_val = criterion(y_pred_valid, y_valid)
        if (loss.item() + loss_val.item() < tloss_min + vloss_min):
            tloss_min = loss.item()
            vloss_min = loss_val.item()
            best_epoch = epoch + 1
            best_model = copy.deepcopy(net.state_dict())

        writer.add_scalar('iGPINN/Loss/valid', loss_val.item(), epoch + 1)

        if (epoch + 1) % 100 == 0:
            with torch.no_grad():
                M, D = net.physics_params()
                print(f"[iGPINN {(epoch + 1):5d}] train loss={loss.item():.3e} | valid loss={loss_val.item():.3e} | M: {M.item():.3f}, D: {D.item():.3f}")
    
    print('Best Performance: epoch', best_epoch, ', tloss', tloss_min, ', vloss', vloss_min)
    return net, best_model


def train_DP(net, t_train, y_train, t_valid, y_valid, args, writer):
    net = net.to(DEVICE)
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(net.parameters(),lr=args.lr)
    y0_valid = y_valid[0]

    tloss_min = float('inf')
    vloss_min = float('inf')
    best_epoch = 0
    best_model = copy.deepcopy(net.state_dict())

    

    print(f"Training with Batch Size {args.batch_size}, Batch Time {args.batch_mstep}...")
    def get_batch():
        s = torch.from_numpy(np.random.choice(np.arange(t_train.shape[0] - args.batch_mstep, dtype=np.int64), args.batch_size, replace=False))
        
        batch_y = torch.stack([y_train[s + i] for i in range(args.batch_mstep)], dim=0)
        batch_t = t_train[:args.batch_mstep]
        
        return batch_t, batch_y

   
    def compute_loss_data(t_data,y_data):

        y0 = y_data[0]

        y_pred = odeint(net, y0, t_data, method='dopri5', rtol=1e-7, atol=1e-9)
        
        loss_data = criterion(y_pred, y_data)
        return loss_data

    epochs = args.epoch_n
    for epoch in range(epochs):
        
        optimizer.zero_grad()

        batch_t, batch_y = get_batch()
        loss = compute_loss_data(batch_t,batch_y)


        loss.backward()

        optimizer.step()

        writer.add_scalar('DP/Loss/train', loss.item(), epoch + 1)
        
        M, D = net.physics_params()
        writer.add_scalar('DP/M', M.item(), epoch + 1)
        writer.add_scalar('DP/D', D.item(), epoch + 1)

        net.eval()
        with torch.no_grad():
            y_pred = odeint(net, y0_valid, t_valid, method='dopri5', rtol=1e-7, atol=1e-9)
            loss_val = criterion(y_pred, y_valid)
        if (loss.item() + loss_val.item() < tloss_min + vloss_min):
            tloss_min = loss.item()
            vloss_min = loss_val.item()
            best_epoch = epoch + 1
            best_model = copy.deepcopy(net.state_dict())
        
        writer.add_scalar('DP/Loss/valid', loss_val.item(), epoch + 1)

        if (epoch + 1) % 100 == 0:
            with torch.no_grad():
                M, D = net.physics_params()
                print(f"[DP {(epoch + 1):5d}] train loss={loss.item():.3e} | valid loss={loss_val.item():.3e} | M: {M.item():.3f}, D: {D.item():.3f}")

    print('Best Performance: epoch', best_epoch, ', tloss', tloss_min, ', vloss', vloss_min)
    return net, best_model


def train_NODEC(net, t_train, y_train, t_valid, y_valid, args, u, writer):
    net = net.to(DEVICE)
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(net.parameters(),lr=args.lr)

    n_trajectory = y_train.shape[0]
    assert n_trajectory == u.shape[0]
    
    valid_idx = np.random.choice(np.arange(n_trajectory), 1, replace=False).item()
    print('valid_idx', valid_idx)
    u_valid = u[valid_idx]
    t_valid = t_valid[valid_idx]
    y_valid = y_valid[valid_idx]
    y0_valid = y_valid[0]

    tloss_min = float('inf')
    vloss_min = float('inf')
    best_epoch = 0
    best_model = copy.deepcopy(net.state_dict())


    print(f"Training with Batch Size {args.batch_size}, Batch Time {args.batch_mstep}...")
    def get_batch():
        nsteps = t_train.shape[1]
        s = torch.from_numpy(np.random.choice(np.arange(nsteps - args.batch_mstep, dtype=np.int64), args.batch_size, replace=False))
        i_trajectory = torch.from_numpy(np.random.choice(np.arange(n_trajectory), args.batch_size, replace=True))
        
        batch_y = torch.stack([y_train[i_trajectory, s + i] for i in range(args.batch_mstep)], dim=0)
        batch_t = t_train[0, :args.batch_mstep]
        batch_u = u[i_trajectory]
        
        return batch_t, batch_y, batch_u 


    def compute_loss_data(t_data,y_data):
            
        if not t_data.requires_grad:
            t_data.requires_grad = True
        
        y0 = y_data[0]

        delta_star = y0[...,0] / net.delta_scale
        omega_star = y0[...,1] / net.omega_scale
        y0_star = torch.stack([delta_star, omega_star],dim=1)
        y_star = odeint(net, y0_star, t_data, method='dopri5', rtol=1e-7, atol=1e-9)
        y_pred = torch.stack([y_star[...,0]*net.delta_scale, y_star[...,1]*net.omega_scale],dim=2)

        loss_data = criterion(y_pred, y_data)
        return loss_data

    epochs = args.epoch_n
    for epoch in range(epochs):
        optimizer.zero_grad()

        batch_t, batch_y, batch_u = get_batch()
        net.set_control(batch_u)
        loss = compute_loss_data(batch_t,batch_y)

        loss.backward()

        optimizer.step()

        writer.add_scalar('NODE/Loss/train', loss.item(), epoch + 1)

        net.eval()
        with torch.no_grad():
            net.set_control(u_valid)
            y_pred = net.predict(t_valid, y0_valid)
            loss_val = criterion(y_pred, y_valid)
        if (loss.item() + loss_val.item() < tloss_min + vloss_min):
            tloss_min = loss.item()
            vloss_min = loss_val.item()
            best_epoch = epoch + 1
            best_model = copy.deepcopy(net.state_dict())
        
        writer.add_scalar('NODE/Loss/valid', loss_val.item(), epoch + 1)

        if (epoch + 1) % 100 == 0:
            print(f"[NODE {(epoch + 1):5d}] | train loss={loss.item():.3e} | valid loss={loss_val.item():.3e}")

    print('Best Performance: epoch', best_epoch, ', tloss', tloss_min, ', vloss', vloss_min)
    return net, best_model


