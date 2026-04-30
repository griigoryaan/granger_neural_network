import torch
import torch.nn as nn

class LSTM(nn.Module):
    def __init__(self, num_series, hidden):
        super(LSTM, self).__init__()
        self.p = num_series
        self.hidden = hidden
        self.lstm = nn.LSTM(num_series, hidden, batch_first=True)
        self.lstm.flatten_parameters()
        self.linear = nn.Conv1d(hidden, 1, 1)

    def init_hidden(self, batch):
        device = self.lstm.weight_ih_l0.device
        return (torch.zeros(1, batch, self.hidden, device=device),
                torch.zeros(1, batch, self.hidden, device=device))

    def forward(self, X, hidden=None):
        if hidden is None:
            hidden = self.init_hidden(X.shape[0])
        X, hidden = self.lstm(X, hidden)
        X = X.transpose(2, 1)
        X = self.linear(X)
        return X.transpose(2, 1), hidden

class cLSTM(nn.Module):
    def __init__(self, num_series, hidden):
        super(cLSTM, self).__init__()
        self.p = num_series
        self.hidden = hidden
        self.networks = nn.ModuleList([
            LSTM(num_series, hidden) for _ in range(num_series)])

    def forward(self, X, hidden=None):
        if hidden is None:
            hidden = [None for _ in range(self.p)]
        pred = [self.networks[i](X, hidden[i]) for i in range(self.p)]
        pred, hidden = zip(*pred)
        pred = torch.cat(pred, dim=2)
        return pred, hidden

    def GC(self, threshold=True):
        GC = [torch.norm(net.lstm.weight_ih_l0, dim=0)
              for net in self.networks]
        GC = torch.stack(GC)
        if threshold:
            return (GC > 0).int()
        else:
            return GC