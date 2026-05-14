import torch
from torch import nn
from d2l import torch as d2l
from common import *
device = torch.device('cpu')

def corr2d(X, K):
    h, w = K.shape
    Y = torch.zeros((X.shape[0] - h + 1, X.shape[1] - w + 1))
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            Y[i, j] = (K * X[i:i+h, j:j+w]).sum()
    return Y

class Conv2D(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(kernel_size))
        self.bias = nn.Parameter(torch.zeros(1))
    def forward(self, X):
        return corr2d(X, self.weight) + self.bias

def run():
    X = torch.ones(6, 8)
    X[:, 2:6] = 0
    K = torch.tensor([[1.0, -1.0]])
    Y = corr2d(X, K)
    conv2d = nn.Conv2d(1, 1, kernel_size=(1, 2), bias=False)
    X = X.reshape((1, 1, 6, 8))
    Y = Y.reshape((1, 1, 6, 7))
    lr = 3e-2
    for i in range(10):
        Y_hat = conv2d(X)
        l = (Y_hat - Y) ** 2
        conv2d.zero_grad()
        l.sum().backward()
        #迭代卷积核
        conv2d.weight.data -= lr * conv2d.weight.grad
        if i % 2 == 0:
            print(f"epoch {i}, loss {l.sum().item():.3f}, conv2d.weight: {conv2d.weight.data}")

if __name__ == "__main__":
    # run()
    X = torch.randn(8, 8)
    X = X.reshape((1, 1) + X.shape)
    print(X.shape)
 



