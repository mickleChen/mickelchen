import collections
import re
from d2l import torch as d2l
import torch
import random
from torch.nn import functional as F
from torch import nn
import math
from common import *
import os

def show_heatmaps(matrices, xlabel, ylabel, titles=None, figsize=(2.5, 2.5), cmap='Reds'):
    """显示热力图"""
    d2l.use_svg_display()
    num_rows, num_cols = matrices.shape[0], matrices.shape[1]
    fig, axes = d2l.plt.subplots(num_rows, num_cols, figsize=figsize, sharex=True, sharey=True, squeeze=False)
    for i, (row_axes, row_matrices) in enumerate(zip(axes, matrices)):
        for j, (ax, matrix) in enumerate(zip(row_axes, row_matrices)):
            pcm = ax.imshow(matrix.detach().numpy(), cmap=cmap)
            if i == num_rows - 1:
                ax.set_xlabel(xlabel)
            if j == 0:
                ax.set_ylabel(ylabel)
            if titles:
                ax.set_title(titles[j])
    fig.colorbar(pcm, ax=axes, shrink=0.6)
    d2l.plt.show()

class NWKernelRegression(nn.Module):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.w = nn.Parameter(torch.rand((1,), requires_grad=True))

    def forward(self, queries, keys, values):
        queries = queries.repeat_interleave(keys.shape[1]).reshape((-1, keys.shape[1]))
        self.attention_weights = nn.functional.softmax(-((queries - keys) * self.w)**2 / 2, dim=1)
        return torch.bmm(self.attention_weights.unsqueeze(1), values.unsqueeze(-1)).reshape(-1)



def test1():
    attention_weights = torch.eye(10).reshape((1, 1, 10, 10))
    show_heatmaps(attention_weights, xlabel='Keys', ylabel='Queries')

def test2():
    n_train = 50
    x_train, _ = torch.sort(torch.rand(n_train) * 5)
    def f(x):
        return 2 * torch.sin(x) + x**0.8
    y_train = f(x_train) + torch.normal(0, 0.5, (n_train,))
    x_test = torch.arange(0, 5, 0.1)
    y_truth = f(x_test)
    n_test = len(x_test)
    y_hat = torch.repeat_interleave(y_train.mean(), n_test)

    d2l.plot(x_test, [y_truth, y_hat], 'x', 'y', legend=['truth', 'pred'], xlim=[0, 5], ylim=[-1, 5])
    d2l.plt.plot(x_train, y_train, 'o', alpha=0.5)
    d2l.plt.show()

def test3():
    n_train = 50
    x_train, _ = torch.sort(torch.rand(n_train) * 5)
    def f(x):
        return 2 * torch.sin(x) + x**0.8
    y_train = f(x_train) + torch.normal(0, 0.5, (n_train,))
    x_test = torch.arange(0, 5, 0.1)
    y_truth = f(x_test)
    n_train = len(x_train)
    X_repeat = x_test.repeat_interleave(n_train).reshape((-1, n_train))
    attention_weights = nn.functional.softmax(-(X_repeat - x_train)**2 / 2, dim=1)
    y_hat = torch.matmul(attention_weights, y_train)

    d2l.plot(x_test, [y_truth, y_hat], 'x', 'y', legend=['truth', 'pred'], xlim=[0, 5], ylim=[-1, 5])
    d2l.plt.plot(x_train, y_train, 'o', alpha=0.5)
    d2l.plt.show()

def test4():
    n_train = 50
    x_train, _ = torch.sort(torch.rand(n_train) * 5)
    def f(x):
        return 2 * torch.sin(x) + x**0.8
    y_train = f(x_train) + torch.normal(0, 0.5, (n_train,))

    X_tile = x_train.repeat_interleave(n_train).reshape((-1, n_train))
    Y_tile = y_train.repeat_interleave(n_train).reshape((-1, n_train))
    keys = X_tile[(1 - torch.eye(n_train)).type(torch.bool)].reshape((n_train, -1))
    values = Y_tile[(1 - torch.eye(n_train)).type(torch.bool)].reshape((n_train, -1))

    net = NWKernelRegression()
    loss = nn.MSELoss(reduction='none')
    trainer = torch.optim.SGD(net.parameters(), lr=0.5)
    animator = d2l.Animator(xlabel='Epoch', ylabel='Loss', xlim=[1, 5])
    for epoch in range(5):
        trainer.zero_grad()
        l = loss(net(x_train, keys, values), y_train)
        l.sum().backward()
        trainer.step()
        print(f'epoch: {epoch + 1}, loss: {float(l.sum()):.6f}')
        animator.add(epoch + 1, float(l.sum()))
    d2l.plt.show()
    



if __name__ == '__main__':
    # test1()
    # test2()
    # test3()
    test4()
