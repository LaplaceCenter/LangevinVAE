import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self, z_dim: int, in_channels: int = 3):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 16, kernel_size=5, stride=2, padding=2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5, stride=2, padding=2)
        self.conv3 = nn.Conv2d(32, 32, kernel_size=5, stride=2, padding=2)
        self.fc = nn.Linear(32 * 4 * 4, 450)
        self.mu = nn.Linear(450, z_dim)
        self.logvar = nn.Linear(450, z_dim)

    def forward(self, x):
        h = F.softplus(self.conv1(x))
        h = F.softplus(self.conv2(h))
        h = F.softplus(self.conv3(h))
        h = h.view(h.size(0), -1)
        h = F.softplus(self.fc(h))
        mu = self.mu(h)
        sigma = F.softplus(self.logvar(h))
        return mu, sigma


class DecoderHead(nn.Module):
    def __init__(self, z_dim: int, out_channels: int, num_mixtures: int = 10):
        super().__init__()
        self.fc1 = nn.Linear(z_dim, 450)
        self.fc2 = nn.Linear(450, 32 * 4 * 4)
        self.deconv1 = nn.ConvTranspose2d(32, 32, kernel_size=5, stride=2, padding=2, output_padding=1)
        self.deconv2 = nn.ConvTranspose2d(32, 16, kernel_size=5, stride=2, padding=2, output_padding=1)
        self.num_mixtures = num_mixtures
        self.out_channels = out_channels
        self.deconv3_mean = nn.ConvTranspose2d(16, out_channels, kernel_size=5, stride=2, padding=2, output_padding=1)
        self.deconv3_logscale = nn.ConvTranspose2d(16, out_channels, kernel_size=5, stride=2, padding=2, output_padding=1)

    def forward(self, z):
        h = F.softplus(self.fc1(z))
        h = F.softplus(self.fc2(h))
        h = h.view(h.size(0), 32, 4, 4)
        h = F.softplus(self.deconv1(h))
        h = F.softplus(self.deconv2(h))
        x_mean = self.deconv3_mean(h)
        x_logscale = self.deconv3_logscale(h)
        return x_mean, x_logscale


class QSLVAE(nn.Module):
    def __init__(self, z_dim: int, K: int, temp_method: str = 'free', vary_eps: str = 'true', max_lf: float = 0.5, init_lf: float = 0.001, init_alpha: float = 0.9, init_T_0: float = 1.5, nu: float = 0.02, num_mixtures: int = 10, in_channels: int = 3):
        super().__init__()
        self.z_dim = z_dim
        self.K = K
        self.nu = nu
        self.encoder = Encoder(z_dim, in_channels)
        self.dec = DecoderHead(z_dim, in_channels, num_mixtures=num_mixtures)
        self.num_mixtures = num_mixtures

        self.max_lf = max_lf
        self.init_lf = init_lf
        self.temp_method = temp_method
        self.vary_eps = vary_eps

        init_lf_vec = torch.full((z_dim,), init_lf)
        init_lf_reparam = torch.log(init_lf_vec / (max_lf - init_lf_vec))
        if vary_eps == 'true':
            init_lf_reparam = init_lf_reparam.expand(K, z_dim).contiguous()
        self.lf_reparam = nn.Parameter(init_lf_reparam)

        if temp_method == 'free':
            init_alpha = torch.full((K,), init_alpha)
            init_alpha_reparam = torch.log(init_alpha / (1 - init_alpha))
            self.alpha_reparam = nn.Parameter(init_alpha_reparam)
        elif temp_method == 'fixed':
            T0_reparam = math.log(init_T_0 - 1)
            self.T0_reparam = nn.Parameter(torch.tensor(T0_reparam))
        else:
            self.register_buffer('alphas_const', torch.ones(K))

    def alphas(self):
        if self.temp_method == 'free':
            return torch.sigmoid(self.alpha_reparam)
        elif self.temp_method == 'fixed':
            T0 = 1 + torch.exp(self.T0_reparam)
            k = torch.arange(1, self.K + 1, device=self.T0_reparam.device, dtype=torch.float32)
            km1 = torch.arange(0, self.K, device=self.T0_reparam.device, dtype=torch.float32)
            temp_sched = (1 - T0) * (k ** 2) / (self.K ** 2) + T0
            temp_sched_m1 = (1 - T0) * (km1 ** 2) / (self.K ** 2) + T0
            return torch.sqrt(temp_sched / temp_sched_m1)
        else:
            return self.alphas_const
    
    def T_0(self):
        if self.temp_method == 'free':
            alphas = torch.sigmoid(self.alpha_reparam)
            return torch.prod(alphas) ** (-2)
        elif self.temp_method == 'fixed':
            return 1 + torch.exp(self.T0_reparam)
        else:
            return 1.0

    def lf_eps(self):
        lf = self.max_lf / (1 + torch.exp(-self.lf_reparam))
        return lf

    def reparameterize(self, mu, sigma):
        sigma = sigma.clamp(min=1e-6)
        eps = torch.randn_like(mu)
        return mu + sigma * eps

    def _dU_dz(self, z, x):
        x_mean, x_logscale = self.dec(z)
        log_likelihood = self.mixture_discretized_logistic_ll(x_mean, x_logscale, x)
        grad = torch.autograd.grad(log_likelihood.sum(), z, create_graph=True)[0]
        return grad

    def _his(self, z0, p0, x):
        z = z0
        p = p0
        lf = self.lf_eps()
        total_volume = 0.0
        
        for k in range(self.K):
            t = lf[k] if self.vary_eps == 'true' and lf.dim() == 2 else lf
            
            kappa_1 = self.PII(0.5 * t, p)
            z_1 = z + 0.5 * t * kappa_1
            grad_log_p = self._dU_dz(z_1, x)
            kappa_2 = kappa_1 + t * grad_log_p
            z = z_1 + 0.5 * t * kappa_2
            p = self.PII(0.5 * t, kappa_2)
            total_volume -= self.nu * t * self.z_dim
        
        volume_K = total_volume
        return z, p, volume_K
    
    def PII(self, t, p):
        if torch.is_tensor(t):
            return p * torch.exp(-self.nu * t)
        else:
            return p * math.exp(-self.nu * t)
    
    def jacobianVolume(self, tau):
        return math.exp(-self.nu * tau)

    def forward(self, x):
        mu, sigma = self.encoder(x)
        z0 = self.reparameterize(mu, sigma)
        
        if self.temp_method != 'none':
            p0 = torch.sqrt(self.T_0()) * torch.randn_like(z0)
        else:
            p0 = torch.randn_like(z0)
        
        zK, pK, volume_K = self._his(z0, p0, x)
        x_mean, x_logscale = self.dec(zK)
        
        return mu, sigma, z0, zK, p0, pK, x_mean, x_logscale, volume_K

    def elbo(self, x):
        mu, sigma, z0, zK, p0, pK, x_mean, x_logscale, volume_K = self.forward(x)
        
        log_likelihood = self.mixture_discretized_logistic_ll(x_mean, x_logscale, x)
        
        log_q_phi0 = -0.5 * torch.sum(((z0 - mu) / sigma.clamp(min=1e-6)) ** 2, dim=1)
        log_q_phi0 = log_q_phi0 - torch.sum(torch.log(sigma.clamp(min=1e-6)), dim=1)
        log_q_phi0 = log_q_phi0 - 0.5 * self.z_dim * torch.log(2 * torch.tensor(math.pi))
        
        final_velocity_term = -0.5 * torch.sum(pK * pK, dim=1)
        constant_term = 0.5 * self.z_dim
        
        elbo = log_likelihood - log_q_phi0 + volume_K + final_velocity_term + constant_term
        
        return torch.mean(elbo)

    def nll(self, x, n_is: int = 64):
        batch = x.size(0)
        samples = []
        for _ in range(n_is):
            mu, sigma, z0, zK, p0, pK, x_mean, x_logscale, volume_K = self.forward(x)
            expected_log_likelihood = self.mixture_discretized_logistic_ll(x_mean, x_logscale, x)
            sum_log_sigma = torch.sum(torch.log(sigma), dim=1)
            log_prob_zK = -0.5 * torch.sum(zK * zK, dim=1)
            log_prob_pK = -0.5 * torch.sum(pK * pK, dim=1)
            
            log_prob_z0 = -0.5 * torch.sum(((z0 - mu) / sigma) ** 2, dim=1)
            log_prob_p0 = -1.0 / (2 * self.T_0()) * torch.sum(p0 * p0, dim=1)
            
            nll_sample = (expected_log_likelihood + log_prob_zK + log_prob_pK 
                         + sum_log_sigma - log_prob_z0 - log_prob_p0)
            samples.append(nll_sample)
            
        stacked = torch.stack(samples, dim=0)
        lse = torch.logsumexp(stacked, dim=0)
        nll = math.log(n_is) - torch.mean(lse)
        
        return nll

    def mixture_discretized_logistic_ll(self, mean, logscale, sample, binsize=1.0/256.0):
        scale = torch.exp(logscale.clamp(max=7.0))
        centered = (torch.floor(sample / binsize) * binsize - mean) / scale
        
        upper = centered + binsize / scale
        lower = centered
        
        sigmoid_upper = torch.sigmoid(upper)
        sigmoid_lower = torch.sigmoid(lower)
        
        diff = sigmoid_upper - sigmoid_lower
        diff = torch.clamp(diff, min=1e-12)
        
        logp = torch.log(diff)
        return torch.sum(logp, dim=[1, 2, 3])
