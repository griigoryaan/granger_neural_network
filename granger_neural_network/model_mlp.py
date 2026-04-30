import torch
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, num_series, lag, hidden):
        super(MLP, self).__init__()
        self.p = num_series
        self.lag = lag
        self.hidden = hidden
        self.network = nn.Sequential(
            nn.Linear(num_series * lag, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, X):
        return self.network(X)


class cMLP(nn.Module):
    def __init__(self, num_series, lag, hidden):
        super(cMLP, self).__init__()
        self.p = num_series
        self.lag = lag
        self.hidden = hidden
        self.networks = nn.ModuleList([
            MLP(num_series, lag, hidden)
            for _ in range(num_series)
        ])

    def forward(self, X):
        pred = [self.networks[i](X)
                for i in range(self.p)]
        return torch.cat(pred, dim=1)

    def GC(self, threshold=True):
        GC = []
        for net in self.networks:
            W = net.network[0].weight
            norm = W.view(self.hidden,
                          self.p,
                          self.lag)
            norm = torch.norm(norm, dim=(0, 2))
            GC.append(norm)
        GC = torch.stack(GC)
        if threshold:
            return (GC > 0).int()
        else:
            return GC