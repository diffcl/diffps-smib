import os
import argparse
import yaml
import torch

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def read_Params(ifile='params.yaml'):
    
    with open(ifile) as f:
        default_params = yaml.load(f, Loader=yaml.FullLoader)
        print('READ params.yaml')
        
    parser = argparse.ArgumentParser()
    parser.add_argument('--datadir', default=default_params['datadir'])
    parser.add_argument('--data', default=default_params['data'])
    parser.add_argument('--t_init', type=float, default=default_params['t_init'])
    parser.add_argument('--t_final', type=float, default=default_params['t_final'])
    parser.add_argument('--delta0', type=float, default=default_params['delta0'])
    parser.add_argument('--omega0', type=float, default=default_params['omega0'])
    parser.add_argument('--P_m', type=float, default=default_params['P_m'])
    parser.add_argument('--E', type=float, default=default_params['E'])
    parser.add_argument('--V_inf', type=float, default=default_params['V_inf'])
    parser.add_argument('--X', type=float, default=default_params['X'])
    parser.add_argument('--D', type=float, default=default_params['D'])
    parser.add_argument('--M', type=float, default=default_params['M'])
    parser.add_argument('--noise', type=float, default=default_params['noise'])
    parser.add_argument('--n_point', type=int, default=default_params['n_point'])
    parser.add_argument('--split', type=float, default=default_params['split'])
    parser.add_argument('--n_colloc', type=int, default=default_params['n_colloc'])
    parser.add_argument('--n_data', type=int, default=default_params['n_data'])
    parser.add_argument('--seed', type=int, default=default_params['seed'])
    parser.add_argument('--epoch_p', type=int, default=default_params['epoch_p'])
    parser.add_argument('--epoch_n', type=int, default=default_params['epoch_n'])
    parser.add_argument('--batch_size', type=int, default=default_params['batch_size'])
    parser.add_argument('--batch_mstep', type=int, default=default_params['batch_mstep'])
    parser.add_argument('--lr', type=float, default=default_params['lr'])
    parser.add_argument('--lambda_data', type=float, default=default_params['lambda_data'])
    parser.add_argument('--lambda_ic', type=float, default=default_params['lambda_ic'])
    parser.add_argument('--lambda_grad', type=float, default=default_params['lambda_grad'])
    parser.add_argument('--lambda_reg', type=float, default=default_params['lambda_reg'])
    
    args = parser.parse_args()

    str = os.getcwd()
    current_dir = str.split('/')[-1]
    print('current directory >> ' + current_dir + ' <<')
    
    data_dir = os.path.abspath(os.path.join(args.datadir))
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
    
    return args