import torch
from tqdm import tqdm
from .checkpoints import save_checkpoint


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
