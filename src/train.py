# Imports
import torch
import torch.nn as nn

from pathlib import Path
from sklearn.metrics import accuracy_score

from .data.dataset import create_dataloaders
from .models.lstm import ASLClassifier
from .evaluate import collect_predictions

import argparse

from copy import deepcopy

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

        total_loss += loss.item() * labels.size(0)

    # Return the average loss for this epoch.
    return total_loss / len(train_loader.dataset)


# Validation function, calculate both validation loss and accuracy
def validate_one_epoch(model, val_loader, criterion, device):

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for videos, lengths, labels in val_loader:
            videos = videos.to(device)
            labels = labels.to(device)

            outputs = model(videos, lengths)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total

def train_model(
    model,
    train_loader,
    val_loader,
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
    validation_losses = []
    validation_accuracies = []

    # best model variables initialization
    best_val_accuracy = -1.0
    best_model_state = None
    best_epoch = 0

    for epoch in range(num_epochs):
        average_loss = train_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        training_losses.append(average_loss)

        val_loss, val_accuracy = validate_one_epoch(
            model=model,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
        )

        validation_losses.append(val_loss)
        validation_accuracies.append(val_accuracy)

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_model_state = deepcopy(model.state_dict())
            best_epoch = epoch + 1

        print(
            f"Epoch [{epoch + 1}/{num_epochs}] "
            f"Train loss: {average_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_accuracy:.2%}"
        )

    model.load_state_dict(best_model_state)

    print(f"Best Epoch: {best_epoch} | "
          f"Best Validation Accuracy: {best_val_accuracy:.2%}"
          )

    return (model,
            training_losses,
            validation_losses,
            validation_accuracies, device)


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

    # Configuration of hyperparameters
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bidirectional", action="store_true")

    args = parser.parse_args()

    # setting the seed
    torch.manual_seed(args.seed)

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
        "hidden_size": args.hidden_size,
        "num_classes": len(label_to_id),
        "bidirectional": args.bidirectional,
    }

    # instantiate the model
    model = ASLClassifier(**model_config)

    # Initiate training
    model, training_losses, validation_losses, validation_accuracies, device = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.epochs,
        learning_rate=args.learning_rate,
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

    # Save the model
    torch.save({
        "model_state_dict": model.state_dict(),
        "model_config": model_config,
        "label_to_id": label_to_id,
        "validation_accuracy": val_accuracy,
        "training_losses": training_losses,
        "normalize": args.normalize,
        "validation_losses": validation_losses,
        "validation_accuracies": validation_accuracies,
    }, checkpoint_path)

    print(f"Checkpoint saved to {checkpoint_path}")

if __name__ == "__main__":
    main()
