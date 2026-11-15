
import torch
from pathlib import Path

from helper_lib.model import EnergyModel
from helper_lib.data_loader import get_data_loader
from helper_lib.trainer import train_energy


def main():
    torch.manual_seed(42)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load CIFAR-10 images
    train_loader = get_data_loader(
        "data",
        batch_size=8,
        train=True,
        image_size=32,
        normalize=True
    )

    # Initialize model and optimizer
    model = EnergyModel()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.0001
    )

    # Initial training run
    model = train_energy(
        model,
        train_loader,
        optimizer,
        device=device,
        epochs=1,
        steps=5,
        max_batches=25
    )

    # Save trained model weights
    model_path = Path("models/energy_model.pth")
    model_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), model_path)

    print(f"Energy Model saved to {model_path}")


if __name__ == "__main__":
    main()
