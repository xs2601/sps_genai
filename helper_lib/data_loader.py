
import torch
from torchvision import datasets, transforms


def get_data_loader(
    data_dir,
    batch_size=32,
    train=True,
    image_size=64,
    normalize=False
):
    transform_steps = [
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor()
    ]

    # Energy and diffusion models use pixels in [-1, 1]
    if normalize:
        transform_steps.append(
            transforms.Normalize(
                mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5)
            )
        )

    transform = transforms.Compose(transform_steps)

    dataset = datasets.CIFAR10(
        root=data_dir,
        train=train,
        download=True,
        transform=transform
    )

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train
    )

    return loader
