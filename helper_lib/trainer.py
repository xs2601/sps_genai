import torch
from tqdm import tqdm
from .checkpoints import save_checkpoint
import math
from itertools import islice

def train_model(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    device="cpu",
    epochs=10,
    checkpoint_dir="checkpoints"
):
    """
    Enhanced training loop with checkpoint functionality
    """

    model = model.to(device)
    best_accuracy = 0.0

    for epoch in range(epochs):

        # --------------------
        # Training
        # --------------------
        model.train()

        running_loss = 0.0
        running_correct = 0
        running_total = 0

        train_loader_with_progress = tqdm(
            train_loader,
            ncols=120,
            desc=f"Epoch {epoch + 1}/{epochs}"
        )

        for inputs, labels in train_loader_with_progress:

            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(inputs)

            _, predicted = torch.max(outputs.data, 1)

            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            running_total += labels.size(0)
            running_correct += (
                predicted == labels
            ).sum().item()

        train_loss = running_loss / len(train_loader)
        train_accuracy = (
            100 * running_correct / running_total
        )

        # --------------------
        # Validation
        # --------------------
        model.eval()

        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for inputs, labels in val_loader:

                inputs = inputs.to(device)
                labels = labels.to(device)

                outputs = model(inputs)

                loss = criterion(outputs, labels)

                val_loss += loss.item()

                _, predicted = torch.max(
                    outputs.data, 1
                )

                val_total += labels.size(0)
                val_correct += (
                    predicted == labels
                ).sum().item()

        val_loss = val_loss / len(val_loader)

        val_accuracy = (
            100 * val_correct / val_total
        )

        # --------------------
        # Save checkpoint
        # --------------------
        checkpoint_path = save_checkpoint(
            model,
            optimizer,
            epoch + 1,
            val_loss,
            val_accuracy,
            checkpoint_dir
        )

        # Save best model
        if val_accuracy > best_accuracy:

            best_accuracy = val_accuracy

            save_checkpoint(
                model,
                optimizer,
                epoch + 1,
                val_loss,
                val_accuracy,
                checkpoint_dir=f"{checkpoint_dir}/best"
            )

            print(
                f"New best model saved! "
                f"Accuracy: {val_accuracy:.2f}%"
            )

        print(
            f"Epoch {epoch + 1}: "
            f"Train Loss={train_loss:.4f}, "
            f"Train Accuracy={train_accuracy:.2f}%, "
            f"Val Loss={val_loss:.4f}, "
            f"Val Accuracy={val_accuracy:.2f}%"
        )

        print(
            f"Checkpoint saved: {checkpoint_path}"
        )

    return model


def train_gan(
    generator,
    discriminator,
    train_loader,
    device="cpu",
    epochs=10,
    noise_dim=100,
    lr=0.0002
):
    """
    Train a GAN using alternating discriminator
    and generator updates.
    """

    generator = generator.to(device)
    discriminator = discriminator.to(device)

    criterion = torch.nn.BCELoss()

    optimizer_g = torch.optim.Adam(
        generator.parameters(), lr=lr, betas=(0.5, 0.999)
    )
    optimizer_d = torch.optim.Adam(
        discriminator.parameters(), lr=lr, betas=(0.5, 0.999)
    )

    for epoch in range(epochs):
        generator.train()
        discriminator.train()

        total_g_loss = 0.0
        total_d_loss = 0.0

        progress = tqdm(
            train_loader,
            desc=f"GAN Epoch {epoch + 1}/{epochs}"
        )

        for real_images, _ in progress:
            real_images = real_images.to(device)
            batch_size = real_images.size(0)

            real_labels = torch.ones(batch_size, 1, device=device)
            fake_labels = torch.zeros(batch_size, 1, device=device)

            # --------------------
            # Train Discriminator
            # --------------------
            noise = torch.randn(batch_size, noise_dim, device=device)
            fake_images = generator(noise)

            optimizer_d.zero_grad()

            real_loss = criterion(
                discriminator(real_images), real_labels
            )
            fake_loss = criterion(
                discriminator(fake_images.detach()), fake_labels
            )

            d_loss = real_loss + fake_loss
            d_loss.backward()
            optimizer_d.step()

            # --------------------
            # Train Generator
            # --------------------
            optimizer_g.zero_grad()

            noise = torch.randn(batch_size, noise_dim, device=device)
            generated_images = generator(noise)

            g_loss = criterion(
                discriminator(generated_images), real_labels
            )

            g_loss.backward()
            optimizer_g.step()

            total_g_loss += g_loss.item()
            total_d_loss += d_loss.item()

        print(
            f"Epoch {epoch + 1}/{epochs}: "
            f"G Loss={total_g_loss / len(train_loader):.4f}, "
            f"D Loss={total_d_loss / len(train_loader):.4f}"
        )

    return generator, discriminator


def train_energy_step(
    model,
    real_images,
    optimizer,
    replay_images=None,
    steps=10,
    step_size=10.0,
    noise_std=0.005,
    alpha=0.1
):
    """
    Perform one Energy Model training step.
    """

    from .energy_sampler import generate_energy_samples

    device = next(model.parameters()).device
    real_images = real_images.to(device)

    # Start from random images or previously generated samples
    if replay_images is None:
        initial_images = torch.empty_like(
            real_images
        ).uniform_(-1, 1)
    else:
        initial_images = replay_images.to(device)

    # Generate negative examples using Langevin sampling
    fake_images = generate_energy_samples(
        model,
        initial_images,
        steps=steps,
        step_size=step_size,
        noise_std=noise_std
    )

    # Add a small amount of noise to real images
    real_images = (
        real_images + torch.randn_like(real_images) * noise_std
    ).clamp(-1, 1)

    model.train()

    # Calculate energy scores
    real_energy = model(real_images)
    fake_energy = model(fake_images)

    # Contrastive divergence loss
    contrastive_loss = (
        real_energy.mean() - fake_energy.mean()
    )

    # Regularization
    regularization = alpha * (
        real_energy.square().mean()
        + fake_energy.square().mean()
    )

    loss = contrastive_loss + regularization

    # Update model weights
    optimizer.zero_grad()
    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=0.1
    )

    optimizer.step()

    return loss.item(), fake_images.detach()



def train_energy(
    model,
    train_loader,
    optimizer,
    device="cpu",
    epochs=1,
    steps=10,
    max_batches=None
):
    """
    Train an Energy-Based Model on CIFAR-10.
    """

    model = model.to(device)
    replay_images = None

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        batches_done = 0

        progress = tqdm(
            train_loader,
            desc=f"Energy Epoch {epoch + 1}/{epochs}"
        )

        for batch_idx, (real_images, _) in enumerate(progress):

            # Optionally limit batches for quick testing
            if max_batches is not None and batch_idx >= max_batches:
                break

            # Reset replay images if batch sizes differ
            if (
                replay_images is not None
                and replay_images.size(0) != real_images.size(0)
            ):
                replay_images = None

            loss, replay_images = train_energy_step(
                model,
                real_images,
                optimizer,
                replay_images=replay_images,
                steps=steps
            )

            total_loss += loss
            batches_done += 1

            progress.set_postfix(
                loss=f"{loss:.4f}"
            )

        if batches_done > 0:
            avg_loss = total_loss / batches_done

            print(
                f"Epoch {epoch + 1}/{epochs}: "
                f"Average Loss={avg_loss:.4f}"
            )

    return model


def cosine_diffusion_schedule(t):
    """
    Return signal and noise rates for each timestep.
    Based on the offset cosine schedule in Module 8.
    """

    min_signal_rate = 0.02
    max_signal_rate = 0.95

    start_angle = math.acos(max_signal_rate)
    end_angle = math.acos(min_signal_rate)

    angles = start_angle + t * (
        end_angle - start_angle
    )

    signal_rates = torch.cos(angles)
    noise_rates = torch.sin(angles)

    return signal_rates, noise_rates


def train_diffusion(
    model,
    train_loader,
    optimizer,
    device="cpu",
    epochs=1,
    max_batches=None
):
    """
    Train a diffusion noise-prediction model.
    """

    model = model.to(device)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        batches_done = 0

        if max_batches is None:
            batches = train_loader
            total_batches = len(train_loader)
        else:
            total_batches = min(max_batches, len(train_loader))
            batches = islice(train_loader, total_batches)

        progress = tqdm(
            batches,
            total=total_batches,
            desc=f"Diffusion Epoch {epoch + 1}/{epochs}"
        )

        for clean_images, _ in progress:
            clean_images = clean_images.to(device)

            # Generate random noise
            noise = torch.randn_like(clean_images)

            # Pick random timesteps for each image
            t = torch.rand(
                clean_images.size(0), 1, 1, 1,
                device=device
            )

            # Add noise to the original images
            signal_rates, noise_rates = (
                cosine_diffusion_schedule(t)
            )

            noisy_images = (
                signal_rates * clean_images
                + noise_rates * noise
            )

            # Predict the noise
            predicted_noise = model(noisy_images, t)

            # Compare predicted noise with actual noise
            loss = torch.nn.functional.mse_loss(
                predicted_noise,
                noise
            )

            # Update model weights
            optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0
            )

            optimizer.step()

            total_loss += loss.item()
            batches_done += 1

            progress.set_postfix(loss=f"{loss.item():.4f}")

        if batches_done > 0:
            average_loss = total_loss / batches_done

            print(
                f"Epoch {epoch + 1}/{epochs}: "
                f"Average Loss={average_loss:.4f}"
            )

    return model
