import collections
import re
from d2l import torch as d2l
import torch
import random
from torch.nn import functional as F
from torch import nn
import math
from common import *

def get_params(vocab_size, num_hiddens, device):
    num_inputs = num_outputs = vocab_size
    
    def normal(shape):
        return torch.randn(shape, device=device) * 0.01

    def three():
        return (normal((num_inputs, num_hiddens)), 
                normal((num_hiddens, num_hiddens)), 
                normal((num_hiddens, num_outputs)))

    W_xz, W_hz, b_z = three() 
    W_xr, W_hr, b_r = three()
    W_xh, W_hh, b_h = three()



