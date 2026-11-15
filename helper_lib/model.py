import torch.nn as nn
import torch.nn.functional as F
import math
import torch

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()

        self.conv1 = nn.Conv2d(
            3, 16, kernel_size=3, stride=1, padding=1
        )

        self.pool = nn.MaxPool2d(
            kernel_size=2, stride=2
        )

        self.conv2 = nn.Conv2d(
            16, 32, kernel_size=3, stride=1, padding=1
        )

        self.fc1 = nn.Linear(
            32 * 16 * 16,
            100
        )

        self.fc2 = nn.Linear(
            100,
            10
        )

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)

        x = F.relu(self.conv2(x))
        x = self.pool(x)

        x = x.view(-1, 32 * 16 * 16)

        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return x



class GANGenerator(nn.Module):
    def __init__(self, noise_dim=100):
        super().__init__()

        self.fc = nn.Linear(noise_dim, 7 * 7 * 128)

        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.ConvTranspose2d(64, 1, kernel_size=4, stride=2, padding=1),
            nn.Tanh()
        )

    def forward(self, z):
        x = self.fc(z)
        x = x.view(z.size(0), 128, 7, 7)
        x = self.upsample(x)
        return x


class GANDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2),

            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),

            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)


class EnergyModel(nn.Module):
    def __init__(self):
        super().__init__()

        # CIFAR-10 images have 3 color channels (RGB)
        self.conv1 = nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1)

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64 * 2 * 2, 64)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        x = F.silu(self.conv1(x))
        x = F.silu(self.conv2(x))
        x = F.silu(self.conv3(x))
        x = F.silu(self.conv4(x))

        x = self.flatten(x)
        x = F.silu(self.fc1(x))

        return self.fc2(x)


class SinusoidalEmbedding(nn.Module):
    def __init__(self, num_frequencies=16):
        super().__init__()

        frequencies = torch.exp(
            torch.linspace(
                math.log(1.0),
                math.log(1000.0),
                num_frequencies
            )
        )

        self.register_buffer(
            "speeds",
            (2 * math.pi * frequencies).view(1, -1)
        )

    def forward(self, t):
        t = t.reshape(-1, 1)
        angles = t * self.speeds

        return torch.cat(
            [torch.sin(angles), torch.cos(angles)],
            dim=1
        )


class DiffusionResBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.shortcut = (
            nn.Conv2d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3, padding=1
        )
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, 3, padding=1
        )

    def forward(self, x):
        return self.shortcut(x) + self.conv2(
            F.silu(self.conv1(x))
        )


class DiffusionDownBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.blocks = nn.ModuleList([
            DiffusionResBlock(in_channels, out_channels),
            DiffusionResBlock(out_channels, out_channels)
        ])

        self.pool = nn.AvgPool2d(2)

    def forward(self, x, skips):
        for block in self.blocks:
            x = block(x)
            skips.append(x)

        return self.pool(x)


class DiffusionUpBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.blocks = nn.ModuleList([
            DiffusionResBlock(
                in_channels + out_channels, out_channels
            ),
            DiffusionResBlock(
                out_channels + out_channels, out_channels
            )
        ])

    def forward(self, x, skips):
        x = F.interpolate(
            x,
            scale_factor=2,
            mode="bilinear",
            align_corners=False
        )

        for block in self.blocks:
            x = block(torch.cat([x, skips.pop()], dim=1))

        return x


class DiffusionUNet(nn.Module):
    def __init__(self, image_size=32, channels=3):
        super().__init__()

        self.image_size = image_size
        self.channels = channels

        self.time_embed = SinusoidalEmbedding(16)
        self.input_conv = nn.Conv2d(channels, 32, 1)

        self.down1 = DiffusionDownBlock(64, 32)
        self.down2 = DiffusionDownBlock(32, 64)
        self.down3 = DiffusionDownBlock(64, 96)

        self.middle = nn.Sequential(
            DiffusionResBlock(96, 128),
            DiffusionResBlock(128, 128)
        )

        self.up1 = DiffusionUpBlock(128, 96)
        self.up2 = DiffusionUpBlock(96, 64)
        self.up3 = DiffusionUpBlock(64, 32)

        self.output_conv = nn.Conv2d(32, channels, 1)

        nn.init.zeros_(self.output_conv.weight)
        nn.init.zeros_(self.output_conv.bias)

    def forward(self, noisy_images, t):
        skips = []

        x = self.input_conv(noisy_images)

        # Encode the noise timestep
        t_emb = self.time_embed(t)
        t_emb = t_emb[:, :, None, None].expand(
            -1, -1, x.shape[-2], x.shape[-1]
        )

        x = torch.cat([x, t_emb], dim=1)

        # Downsampling
        x = self.down1(x, skips)
        x = self.down2(x, skips)
        x = self.down3(x, skips)

        # Bottleneck
        x = self.middle(x)

        # Upsampling
        x = self.up1(x, skips)
        x = self.up2(x, skips)
        x = self.up3(x, skips)

        return self.output_conv(x)


def get_model(model_name):
    if model_name == "CNN":
        return SimpleCNN()

    raise ValueError(
        f"Unknown model name: {model_name}"
    )