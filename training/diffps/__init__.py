__version__ = "0.1.0"
__author__ = "Shinhoo Kang, Sangwook Kim"

import torch


def set_matmul_highest():
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


set_matmul_highest()

from diffps import train
from diffps import data
from diffps import config
from diffps import net

__all__=[
    'train',
    'data',
    'config',
    'net'
]

if __name__=="__main__":
  pass
