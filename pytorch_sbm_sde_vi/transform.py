import torch
from torch import nn
from torch.nn import functional as F

class Transform(nn.Module): # constrained -> unconstrained
    def __init__(self):
        super().__init__()

class IdentityTransform(Transform):
    def forward(self, x):
        return x

    def log_abs_det_jacobian(self, x):
        return torch.zeros_like(x)

    def inv(self, y):
        return y

class ExpTransform(Transform):
    def forward(self, x):
        return x.exp()

    def inv(self, y):
        return x.log()

class SoftplusTransform(Transform):
    def __init__(self, threshold=20, loc=0):
        super().__init__()
        self.threshold = threshold
        self.loc = loc

    def forward(self, x):
        y = F.softplus(x, threshold=self.threshold) + self.loc
        return y #torch.clamp(y, min=1e-6, max=None)

    def inv(self, y):
        tmp = y - self.loc
        x = torch.log(torch.expm1(tmp))
        x[tmp > self.threshold] = tmp[tmp > self.threshold]
        return x

class SoftplusInvTransform(Transform):
    def __init__(self, threshold=20, loc=0):
        super().__init__()
        self.threshold = threshold
        self.loc = loc

    def forward(self, x):
        tmp = x - self.loc
        y = torch.log(torch.expm1(tmp))
        y[tmp > self.threshold] = tmp[tmp > self.threshold]
        return y #torch.log(torch.expm1(x)) #torch.log(torch.exp(x) - 1)

    def log_abs_det_jacobian(self, x):
        return -torch.log(-torch.expm1(-x)) * (x <= self.threshold) #, x - torch.log(torch.exp(x) - 1)

    def inv(self, y): # softplus: y is unconstrained -> x is constrained
        # reverts to identity if input > 20
        x = F.softplus(y, threshold=self.threshold) + self.loc #+ 1e-6
        return x #torch.clamp(x, min=1e-6, max=None) #torch.log1p(torch.exp(y)) #torch.log(1 + torch.exp(y))

class ScaledSoftplusInvTransform(Transform):
    def __init__(self, threshold=20, loc=0):
        super().__init__()
        self.threshold = threshold
        self.loc = loc

    def forward(self, x):
        tmp = x - self.loc
        y = torch.log(torch.expm1(tmp)) + self.loc
        y[x > self.threshold] = x[x > self.threshold]
        return y #torch.log(torch.expm1(x)) #torch.log(torch.exp(x) - 1)

    def log_abs_det_jacobian(self, x):
        return -torch.log(-torch.expm1(self.loc - x)) * (x <= self.threshold) #, x - torch.log(torch.exp(x) - 1)

    def inv(self, y): # softplus: y is unconstrained -> x is constrained
        # reverts to identity if input > 20
        x = F.softplus(y - self.loc, threshold=self.threshold) + self.loc #+ 1e-6
        return x #torch.clamp(x, min=1e-6, max=None) #torch.log1p(torch.exp(y)) #torch.log(1 + torch.exp(y))

class LogitTransform(Transform):
    def __init__(self, lower=0, upper=1):
        super().__init__()
        self.upper = upper
        self.lower = lower

    def forward(self, x):
        rescaled_x = 1.0 * (x - self.lower) / (self.upper - self.lower)
        return torch.log(rescaled_x) - torch.log1p(-rescaled_x)

    def log_abs_det_jacobian(self, x): # x is constrained
        #finfo = torch.finfo(x.dtype)
        #a = LowerBound.apply(x - self.lower, finfo.tiny)
        #b = LowerBound.apply(self.upper - x, finfo.tiny)
        return torch.log(self.upper - self.lower) - torch.log(x - self.lower) - torch.log(self.upper - x)

    def inv(self, y): # y is unconstrained -> x is constrained
        x = torch.sigmoid(y) #1/(1+torch.exp(-y))
        x = (self.upper-self.lower)*x + self.lower

        finfo = torch.finfo(x.dtype)
        #x = LowerBound.apply(x, self.lower + finfo.tiny)
        #x = -LowerBound.apply(-x, -self.upper + finfo.tiny)
        zero = x - x.detach()
        x = x.clamp(min=self.lower + finfo.tiny, max=self.upper - finfo.eps).detach() + zero
        return x

class TanhTransform(Transform):
    def forward(self, x):
        return torch.tanh(x)

    def inv(self, y):
        return torch.atanh(y)

class LowerCholeskyTransform(Transform):
    def __init__(self, pos_transform=ExpTransform()):
        super().__init__()
        self.pos_transform = pos_transform

    def forward(self, x):
        return x.tril(-1) + self.pos_transform(x.diagonal(dim1=-2, dim2=-1)).diag_embed()

    def inv(self, y):
        return y.tril(-1) + self.pos_transform.inv(y.diagonal(dim1=-2, dim2=-1)).diag_embed()
