import torch
from torch import nn
from d2l import torch as d2l
from common import *
from torch.nn import functional as F
device = torch.device('cpu')

def init_weights(m):
    if type(m) == nn.Linear:
        nn.init.xavier_uniform_(m.weight)
        nn.init.zeros_(m.bias)
def get_net():
    net = nn.Sequential(nn.Linear(4, 10), nn.ReLU(), nn.Linear(10, 1))
    net.apply(init_weights)
    return net

def train(net, train_iter, loss, epochs, lr):
    trainer = torch.optim.Adam(net.parameters(), lr=lr)
    for epoch in range(epochs):
        for X, y in train_iter:
            trainer.zero_grad()
            l = loss(net(X), y)
            l.sum().backward()
            trainer.step()
        print(f'epoch {epoch + 1}, loss {d2l.evaluate_loss(net, train_iter, loss):10.5f}')


if __name__ == '__main__':
    T = 1000
    time = torch.arange(1, T + 1, dtype=torch.float32)
    x = torch.sin(0.01 * time) + torch.normal(0, 0.2, size=(T,))
    # d2l.plt.plot(time, x)
    # d2l.plt.show()
    tau = 4
    features = torch.zeros((T - tau, tau), dtype=torch.float32)
    for i in range(tau):
        features[:, i] = x[i: T - tau + i]
    labels = x[tau:].reshape(-1, 1)
    batch_size, n_train = 16, 600
    train_iter = d2l.load_array((features[:n_train], labels[:n_train]),
                                batch_size, is_train=True)
    loss = nn.MSELoss(reduction='none')
    net = get_net()
    train(net, train_iter, loss, 100, 0.01)

    onestep_preds = net(features)
    d2l.plt.plot(time, x.detach().numpy(), 'b-', 'time', 'x')
    d2l.plt.plot(time[tau:], onestep_preds.detach().numpy(), 'r-', 'time', 'x')
    d2l.plt.show()
