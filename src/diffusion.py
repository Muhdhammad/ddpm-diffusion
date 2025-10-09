import torch

class Diffusion:
    def __init__(self, num_diffusion_steps, image_size=(3, 64, 64), start_beta=1e-4, end_beta=0.02, device='cpu'):
        self.num_diffusion_steps = num_diffusion_steps
        self.image_size = image_size
        self.device = device
        # start and end beta
        self.start_beta = start_beta
        self.end_beta = end_beta
        # linear beta schedule
        self.betas = torch.linspace(start=start_beta, end=end_beta, steps=self.num_diffusion_steps, device=device)
        self.alphas = 1 - self.betas
        self.alpha_cumprod = torch.cumprod(self.alphas, dim=0)
        # mean
        self.sqrt_alpha_cumprod = torch.sqrt(self.alpha_cumprod)
        # variance
        self.sqrt_1_minus_alpha_cumprod = torch.sqrt(1 - self.alpha_cumprod)

    def forward_diffusion(self, x0, t):
        noise = torch.randn_like(x0) # gaussian noise with same shape as input image, mean=0, var=1
        noised_image = (
            self.sqrt_alpha_cumprod[t].view(-1, 1, 1, 1) * x0 +
            self.sqrt_1_minus_alpha_cumprod[t].view(-1, 1, 1, 1) * noise
        )
        return noised_image, noise
