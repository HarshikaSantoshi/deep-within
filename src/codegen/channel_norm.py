class ChannelNorm(nn.Module):
    """Population variance for both training and moving statistics, even at N=1."""
    def __init__(self, channels, decay, eps, scale, center):
        super().__init__()
        self.decay, self.eps = decay, eps
        self.gamma = nn.Parameter(torch.ones(channels)) if scale else None
        self.beta = nn.Parameter(torch.zeros(channels)) if center else None
        self.register_buffer("movingMean", torch.zeros(channels))
        self.register_buffer("movingVariance", torch.ones(channels))

    def forward(self, x):
        axes = (0, 2, 3) if x.ndim == 4 else (0,)
        shape = (1, -1, 1, 1) if x.ndim == 4 else (1, -1)
        mean, var = self.movingMean, self.movingVariance
        if self.training:
            var, mean = torch.var_mean(x, dim=axes, correction=0)
            with torch.no_grad():
                self.movingMean.lerp_(mean, 1 - self.decay)
                self.movingVariance.lerp_(var, 1 - self.decay)
        y = (x - mean.view(shape)) * torch.rsqrt(var.view(shape) + self.eps)
        if self.gamma is not None:
            y = y * self.gamma.view(shape)
        if self.beta is not None:
            y = y + self.beta.view(shape)
        return y
