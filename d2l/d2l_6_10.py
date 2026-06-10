import collections
import re
from d2l import torch as d2l
import torch
import random
from torch.nn import functional as F
from torch import nn
import math
from common import *

def get_lstm_params(vocab_size, num_hiddens, device):
    num_inputs = num_outputs = vocab_size
    def normal(shape):
        return torch.randn(shape, device=device) * 0.01
    def three():
        return (normal((num_inputs, num_hiddens)), 
                normal((num_hiddens, num_hiddens)), 
                torch.zeros(num_hiddens, device=device))

    W_xi, W_hi, b_i = three()
    W_xf, W_hf, b_f = three()
    W_xo, W_ho, b_o = three()
    W_xc, W_hc, b_c = three()
    W_hq = normal((num_hiddens, num_outputs))
    b_q = torch.zeros(num_outputs, device=device)
    params = [W_xi, W_hi, b_i, W_xf, W_hf, b_f, W_xo, W_ho, b_o, W_xc, W_hc, b_c, W_hq, b_q]
    for param in params:
        param.requires_grad = True
    return params

def init_lstm_state(batch_size, num_hiddens, device):
    return (torch.zeros((batch_size, num_hiddens), device=device), 
            torch.zeros((batch_size, num_hiddens), device=device))

def lstm(inputs, state, params):
    W_xi, W_hi, b_i, W_xf, W_hf, b_f, W_xo, W_ho, b_o, W_xc, W_hc, b_c, W_hq, b_q = params
    H, C = state
    outputs = []
    for X in inputs:
        I = torch.sigmoid(X @ W_xi + H @ W_hi + b_i)
        F = torch.sigmoid(X @ W_xf + H @ W_hf + b_f)
        O = torch.sigmoid(X @ W_xo + H @ W_ho + b_o)
        C_tilda = torch.tanh(X @ W_xc + H @ W_hc + b_c)
        C = F * C + I * C_tilda
        H = O * torch.tanh(C)
        Y = H @ W_hq + b_q
        outputs.append(Y)
    return torch.cat(outputs, dim=0), (H, C)

def test1():
    device = d2l.try_gpu()
    batch_size, num_steps = 32, 35
    train_iter, vocab = d2l.load_data_time_machine(batch_size, num_steps)
    vocab_size, num_hiddens, device = len(vocab), 256, device
    num_epochs, lr = 500, 1
    model = d2l.RNNModelScratch(vocab_size, num_hiddens, device, get_lstm_params, init_lstm_state, lstm)
    d2l.train_ch8(model, train_iter, vocab, lr, num_epochs, device)

def test2():
    device = d2l.try_gpu()
    batch_size, num_steps = 32, 35
    train_iter, vocab = d2l.load_data_time_machine(batch_size, num_steps)
    vocab_size, num_hiddens, device = len(vocab), 256, device
    num_epochs, lr = 500, 1.0
    lstm_layer = nn.LSTM(vocab_size, num_hiddens)
    model = d2l.RNNModel(lstm_layer, vocab_size)
    model = model.to(device)
    d2l.train_ch8(model, train_iter, vocab, lr, num_epochs, device)

def test3():
    device = d2l.try_gpu()
    batch_size, num_steps = 32, 35
    train_iter, vocab = d2l.load_data_time_machine(batch_size, num_steps)
    vocab_size, num_hiddens, num_layers, device = len(vocab), 256, 2, device
    lstm_layer = nn.LSTM(vocab_size, num_hiddens, num_layers)
    model = d2l.RNNModel(lstm_layer, vocab_size)
    model = model.to(device)
    num_epochs, lr = 500, 2.0
    d2l.train_ch8(model, train_iter, vocab, lr, num_epochs, device)

if __name__ == '__main__':
    # test1()
    # test2()
    test3()
