# Imports
import torch
import torch.nn as nn

from pathlib import Path
from sklearn.metrics import accuracy_score

from .data.dataset import create_dataloaders
from .models.lstm import ASLClassifier
from .evaluate import collect_predictions

import argparse

def train_one_epoch(
    model,
    train_loader,
    criterion,
    optimizer,
    device,
):
    """
    Train the model for one epoch.
    """

    model.train()
    total_loss = 0.0

    for videos, lengths, labels in train_loader:
        videos = videos.to(device)
        labels = labels.to(device)

        # Clear gradients from the previous batch.
        optimizer.zero_grad()

        # Make predictions.
        outputs = model(videos, lengths)

        # Compare predictions with the correct labels.
        loss = criterion(outputs, labels)

        # Calculate gradients and update model weights.
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    # Return the average loss for this epoch.
    return total_loss / len(train_loader)


def train_model(
    model,
    train_loader,
    num_epochs=20,
    learning_rate=0.001,
):
    """
    Train the LSTM model for multiple epochs.
    """

    # Use Apple's MPS device when available.
    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    model = model.to(device)

    # CrossEntropyLoss is used for 26-class classification.
    criterion = nn.CrossEntropyLoss()

    # Adam updates the model parameters.
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    training_losses = []

    for epoch in range(num_epochs):
        average_loss = train_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        training_losses.append(average_loss)

        print(
            f"Epoch [{epoch + 1}/{num_epochs}] "
            f"Loss: {average_loss:.4f}"
        )

    return model, training_losses, device

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="experiment_lstm.pth"
    )

    parser.add_argument(
        "--normalize",
        action="store_true"         # if we include --normalize in terminal, args.normalize becomes true
    )

    args = parser.parse_args()

    # Setting up paths
    project_root = Path(__file__).resolve().parents[1]
    metadata_path = project_root / "data" / "preprocessed" / "metadata.csv"
    landmark_dir = project_root / "data" / "preprocessed" / "landmarks"
    checkpoint_dir = project_root / "results" / "checkpoints"

    checkpoint_dir.mkdir(parents=True, exist_ok=True)   # ensures checkpoint dir exists

    # handles dataset loading, label encoding, splitting, padding and batching
    train_loader, val_loader, test_loader, label_to_id, id_to_label = create_dataloaders(
        metadata_path=metadata_path,
        landmark_dir=landmark_dir,
        batch_size=16,
        normalize=args.normalize
    )

    # define model configuration
    model_config = {
        "input_size": 126,
        "hidden_size": 128,\
        "num_classes": len(label_to_id),
    }

    # instantiate the model
    model = ASLClassifier(**model_config)

    # Initiate training
    model, training_losses, device = train_model(
        model=model,
        train_loader=train_loader,
        num_epochs=20,
        learning_rate=0.001,
    )

    # evaluate the trained model on the validation set
    all_labels, all_predictions= collect_predictions(
        model=model,
        data_loader=val_loader,
        device=device,
    )

    val_accuracy = accuracy_score(all_labels, all_predictions)

    print(f"Validation accuracy: {val_accuracy: .2%}")

    # Save the trained model checkpoint
    checkpoint_path = checkpoint_dir / args.checkpoint

    torch.save({
        "model_state_dict": model.state_dict(),
        "model_config": model_config,
        "label_to_id": label_to_id,
        "validation_accuracy": val_accuracy,
        "training_losses": training_losses,
        "normalize": args.normalize,
    }, checkpoint_path)

    print(f"Checkpoint saved to {checkpoint_path}")

if __name__ == "__main__":
    main()
