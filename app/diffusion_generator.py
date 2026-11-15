
import torch
from io import BytesIO
from pathlib import Path
from functools import lru_cache
from torchvision.utils import save_image

from helper_lib.model import DiffusionUNet
from helper_lib.generator import generate_diffusion_samples


MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "diffusion_model.pth"
)


@lru_cache(maxsize=1)
def load_diffusion_model():
    model = DiffusionUNet(
        image_size=32,
        channels=3
    )

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()
    return model


def generate_diffusion_image():
    model = load_diffusion_model()

    image = generate_diffusion_samples(
        model,
        num_images=1,
        image_size=32,
        steps=10
    )

    buffer = BytesIO()

    save_image(
        image,
        buffer,
        format="PNG",
        normalize=True,
        value_range=(-1, 1)
    )

    return buffer.getvalue()
