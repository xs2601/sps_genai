
import torch
from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image

from helper_lib.model import GANGenerator, GANDiscriminator
from helper_lib.trainer import train_gan


# Device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# MNIST preprocessing
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

dataset = datasets.MNIST(
    root="data",
    train=True,
    download=True,
    transform=transform
)

train_loader = DataLoader(
    dataset,
    batch_size=128,
    shuffle=True
)

# Initialize models
generator = GANGenerator()
discriminator = GANDiscriminator()

generator.load_state_dict(
    torch.load("models/gan_generator.pth", map_location=device, weights_only=True)
)

discriminator.load_state_dict(
    torch.load("models/gan_discriminator.pth", map_location=device, weights_only=True)
)

# Train on full MNIST dataset
generator, discriminator = train_gan(
    generator,
    discriminator,
    train_loader,
    device=device,
    epochs=4
)

# Save trained models
Path("models").mkdir(exist_ok=True)

torch.save(generator.state_dict(), "models/gan_generator.pth")
torch.save(discriminator.state_dict(), "models/gan_discriminator.pth")

# Generate sample images
generator.eval()

with torch.no_grad():
    noise = torch.randn(16, 100, device=device)
    generated_images = generator(noise)

save_image(
    generated_images,
    "models/gan_samples.png",
    nrow=4,
    normalize=True,
    value_range=(-1, 1)
)

print("GAN training completed!")
print("Models and sample images saved in models/")
