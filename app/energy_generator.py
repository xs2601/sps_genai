
import torch
from io import BytesIO
from pathlib import Path
from functools import lru_cache
from torchvision.utils import save_image

from helper_lib.model import EnergyModel
from helper_lib.energy_sampler import generate_energy_samples


MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "energy_model.pth"
)


@lru_cache(maxsize=1)
def load_energy_model():
    model = EnergyModel()

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()
    model.requires_grad_(False)

    return model


def generate_energy_image():
    model = load_energy_model()

    # Start with a random RGB image
    initial_image = torch.empty(
        1, 3, 32, 32
    ).uniform_(-1, 1)

    # Generate an image using Langevin sampling
    image = generate_energy_samples(
        model,
        initial_image,
        steps=30
    )

    # Convert the output to PNG
    buffer = BytesIO()

    save_image(
        image,
        buffer,
        format="PNG",
        normalize=True,
        value_range=(-1, 1)
    )

    return buffer.getvalue()
