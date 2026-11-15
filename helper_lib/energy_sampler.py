
import torch


def generate_energy_samples(
    model,
    images,
    steps=30,
    step_size=10.0,
    noise_std=0.005
):
    """
    Generate images using Langevin sampling.
    Images should have pixel values in [-1, 1].
    """

    samples = images.detach()

    for _ in range(steps):

        # Add a small amount of random noise
        with torch.no_grad():
            noise = torch.randn_like(samples) * noise_std
            samples = (samples + noise).clamp(-1.0, 1.0)

        # Calculate gradients with respect to image pixels
        with torch.enable_grad():
            samples = samples.detach().requires_grad_(True)

            energy = model(samples)

            gradients = torch.autograd.grad(
                energy.sum(),
                samples
            )[0]

        # Update pixels to reduce energy
        with torch.no_grad():
            gradients = gradients.clamp(-0.03, 0.03)

            samples = (
                samples - step_size * gradients
            ).clamp(-1.0, 1.0)

    return samples.detach()
