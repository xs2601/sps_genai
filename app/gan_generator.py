
import torch
from io import BytesIO
from pathlib import Path
from functools import lru_cache
from torchvision.utils import save_image

from helper_lib.model import GANGenerator


MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "gan_generator.pth"
)


@lru_cache(maxsize=1)
def load_generator():
    generator = GANGenerator()

    generator.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True
        )
    )

    generator.eval()
    return generator


def generate_gan_image():
    generator = load_generator()

    with torch.no_grad():
        noise = torch.randn(1, 100)
        image = generator(noise)

    buffer = BytesIO()

    save_image(
        image,
        buffer,
        format="PNG",
        normalize=True,
        value_range=(-1, 1)
    )

    return buffer.getvalue()
