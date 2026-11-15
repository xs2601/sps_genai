
import torch
from pathlib import Path

from helper_lib.model import DiffusionUNet
from helper_lib.data_loader import get_data_loader
from helper_lib.trainer import train_diffusion


def main():
    torch.manual_seed(42)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load CIFAR-10 images
    train_loader = get_data_loader(
        "data",
        batch_size=4,
        train=True,
        image_size=32,
        normalize=True
    )

    # Initialize diffusion model
    model = DiffusionUNet(
        image_size=32,
        channels=3
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.0001
    )

    # Short training test
    model = train_diffusion(
        model,
        train_loader,
        optimizer,
        device=device,
        epochs=1,
        max_batches=2
    )

    # Save model weights
    model_path = Path("models/diffusion_model.pth")
    model_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(model.state_dict(), model_path)

    print(f"Diffusion Model saved to {model_path}")


if __name__ == "__main__":
    main()
