
import torch

from .trainer import cosine_diffusion_schedule


@torch.no_grad()
def generate_diffusion_samples(
    model,
    num_images=1,
    image_size=32,
    steps=10
):
    """
    Generate images using deterministic reverse diffusion
    (a DDIM-style sampling process).
    """

    if steps < 1:
        raise ValueError("steps must be at least 1")

    model.eval()

    device = next(model.parameters()).device

    # Start with random Gaussian noise
    images = torch.randn(
        num_images, 3, image_size, image_size,
        device=device
    )

    for i in range(steps):

        # Move from high noise toward low noise
        current_t = 1.0 - i / steps
        next_t = 1.0 - (i + 1) / steps

        t = torch.full(
            (num_images, 1, 1, 1),
            current_t,
            device=device
        )

        t_next = torch.full_like(t, next_t)

        signal, noise = cosine_diffusion_schedule(t)

        # Predict the noise in the image
        predicted_noise = model(images, t)

        # Estimate the original clean image
        predicted_clean = (
            images - noise * predicted_noise
        ) / signal.clamp(min=1e-5)

        predicted_clean = predicted_clean.clamp(-1, 1)

        # Final step: return the estimated clean image
        if i == steps - 1:
            images = predicted_clean
            break

        # Recalculate noise after clipping
        corrected_noise = (
            images - signal * predicted_clean
        ) / noise.clamp(min=1e-5)

        next_signal, next_noise = (
            cosine_diffusion_schedule(t_next)
        )

        # Move one step toward a cleaner image
        images = (
            next_signal * predicted_clean
            + next_noise * corrected_noise
        )

    return images.clamp(-1, 1)
