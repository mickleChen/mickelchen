import collections
import re
from d2l import torch as d2l
import torch
import random
from torch.nn import functional as F
from torch import nn
import math
from common import *

class RNNModel(nn.Module):
    def __init__(self, run_layer, vocab_size, **kwargs):
        super(RNNModel, self).__init__(**kwargs)
        self.rnn = run_layer
        self.vocab_size = vocab_size
        self.num_hiddens = self.rnn.hidden_size

        if not self.rnn.bidirectional:
            self.num_directions = 1
            self.linear = nn.Linear(self.num_hiddens, self.vocab_size)
        else:
            self.num_directions = 2
            self.linear = nn.Linear(self.num_hiddens * 2, self.vocab_size)

    def forward(self, inputs, state):
        X = F.one_hot(inputs.T.long(), self.vocab_size)
        X = X.to(torch.float32)
        Y, state = self.rnn(X, state)
        output = self.linear(Y.reshape(-1, Y.shape[-1]))
        return output, state

    def begin_state(self, device, batch_size=1):
        if not isinstance(self.rnn, nn.LSTM):
            return torch.zeros((self.num_directions * self.rnn.num_layers, 
                                batch_size, self.num_hiddens), device=device)
        else:
            return (torch.zeros((self.rnn.num_directions * self.rnn.num_layers, 
                                batch_size, self.num_hiddens), device=device),
                    torch.zeros((self.rnn.num_directions * self.rnn.num_layers, 
                                batch_size, self.num_hiddens), device=device))

def test1():
    batch_size, num_steps = 32, 35
    train_iter, vocab = d2l.load_data_time_machine(batch_size, num_steps)
    num_hiddens = 256
    run_layer = nn.RNN(len(vocab), num_hiddens)
    state = torch.zeros((1, batch_size, num_hiddens))
    X = torch.rand(size=(batch_size, num_steps, len(vocab)))
    Y, state_new = run_layer(X, state)

def test2():
    device = d2l.try_gpu()
    batch_size, num_steps = 32, 35
    train_iter, vocab = d2l.load_data_time_machine(batch_size, num_steps)
    num_hiddens = 256
    run_layer = nn.RNN(len(vocab), num_hiddens)
    net = RNNModel(run_layer, vocab_size=len(vocab))
    net = net.to(device)
    num_epochs, lr = 50, 1
    d2l.train_ch8(net, train_iter, vocab, lr, num_epochs, device)
    result = d2l.predict_ch8('time_traveller', 10, net, vocab, device)
    print(result)


if __name__ == '__main__':
    # test1()
    test2()
