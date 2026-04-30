import torch
import torch.nn as nn
import numpy as np
from copy import deepcopy

def prox_update(network, lam, lr):
    W = network.lstm.weight_ih_l0
    norm = torch.norm(W, dim=0, keepdim=True)
    W.data = ((W / torch.clamp(norm, min=(lam * lr)))
              * torch.clamp(norm - (lr * lam), min=0.0))
    network.lstm.flatten_parameters()

def regularize(network, lam):
    W = network.lstm.weight_ih_l0
    return lam * torch.sum(torch.norm(W, dim=0))

def train_model_ista(clstm, X, context, lr, max_iter,
                     lam=0, lam_ridge=0, check_every=50, verbose=1):
    p = X.shape[-1]
    loss_fn = nn.MSELoss(reduction='mean')
    train_loss_list = []
    best_loss = np.inf
    best_model = None
    best_it = None

    for it in range(max_iter):
        pred = [clstm.networks[i](X)[0] for i in range(p)]
        loss = sum([loss_fn(pred[i][:, :-1, 0],
                    X[:, 1:, i]) for i in range(p)])
        if lam > 0:
            loss = loss + sum([regularize(net, lam)
                               for net in clstm.networks])
        loss.backward()
        for param in clstm.parameters():
            param.data -= lr * param.grad
        if lam > 0:
            for net in clstm.networks:
                prox_update(net, lam, lr)
        clstm.zero_grad()

        if (it + 1) % check_every == 0:
            mean_loss = loss / p
            train_loss_list.append(mean_loss.detach())
            if verbose > 0:
                print(f'Iter {it+1}, Loss = {mean_loss:.4f}')
                print(f'Связи: {100*torch.mean(clstm.GC().float()):.1f}%')
            if mean_loss < best_loss:
                best_loss = mean_loss
                best_it = it
                best_model = deepcopy(clstm)

    for p1, p2 in zip(clstm.parameters(), best_model.parameters()):
        p1.data = p2.data
    return train_loss_list