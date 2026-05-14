import torch
from torch import nn
from d2l import torch as d2l
from common import *
device = torch.device('cpu')

def block1():
    return nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 4), nn.ReLU())

def block2():
    net = nn.Sequential()
    for i in range(4):
        net.add_module(f'block{i}', block1())
    return net

rgnet = nn.Sequential(block2(), nn.Linear(4, 1))
print(rgnet)
print(rgnet[0][2][2].bias)

def my_init(m):
    print("my_init", *[(name, param.shape) for name, param in m.named_parameters()][0])
    nn.init.uniform_(m.weight, -10, 10)
    m.weight.data *= m.weight.data.abs() >= 5

net =  nn.Linear(4, 1)
net.apply(my_init)
print(net)
print(net.weight)
print(*net.named_parameters())
