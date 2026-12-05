# Imports
from pathlib import Path

import torch
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

from .data.dataset import create_dataloaders
from .models.lstm import ASLClassifier
from .evaluate import collect_predictions, get_device

def main():

    # set up paths
    project_root = Path(__file__).resolve().parents[1]

    checkpoint_dir = project_root / "results" / "checkpoints"
    figure_dir = project_root / "results" / "figures"

    figure_dir.mkdir(parents=True, exist_ok=True)

    checkpoints = {}

    # load all 4 checkpoints into a dictionary
    for name in [
        "baseline_lstm",
        "normalized_lstm",
        "improved_lstm",
        "bidirectional_lstm",
    ]:
        checkpoints[name] = torch.load(
            checkpoint_dir / f"{name}.pth",
            map_location="cpu",
        )

    # list for model names
    model_names = ["Baseline LSTM", "Normalized LSTM", "Improved LSTM", "BiLSTM"]

    accuracies = [
        checkpoint["validation_accuracy"] * 100
        for checkpoint in checkpoints.values()
    ]

    # Plot model comparison
    plt.figure(figsize=(9, 5))

    bars = plt.bar(model_names, accuracies)

    plt.bar_label(bars, fmt="%.2f", padding=3)

    plt.title("Model Validation Accuracy Comparison")
    plt.ylabel("Validation Accuracy (%)")
    plt.ylim(0, 100)
    plt.tight_layout()

    plt.savefig(
        figure_dir / "model_comparison.png",
        dpi=300,
    )

    plt.close()

    # Plot training and validation loss for both improved models
    for name, display_name in [
        ("improved_lstm", "Improved LSTM"),
        ("bidirectional_lstm", "BiLSTM")
    ]:
        checkpoint = checkpoints[name]

        training_losses = checkpoint["training_losses"]
        validation_losses = checkpoint["validation_losses"]

        epochs = range(1, len(training_losses) + 1)

        plt.figure(figsize=(9, 5))

        plt.plot(epochs, training_losses, label="Training Loss")
        plt.plot(epochs, validation_losses, label="Validation Loss")

        plt.title(f"{display_name}: Training and Validation Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Cross-Entropy Loss")
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            figure_dir / f"{name}_loss.png",
            dpi=300,
        )
        plt.close()

    # Compare validation accuracy across epochs
    plt.figure(figsize=(9, 5))

    for name, display_name in [
        ("improved_lstm", "Improved LSTM"),
        ("bidirectional_lstm", "BiLSTM"),
    ]:
        validation_accuracies = [
            accuracy * 100 for accuracy in checkpoints[name]["validation_accuracies"]
        ]

        epochs = range(1, len(validation_accuracies) + 1)

        plt.plot(epochs, validation_accuracies, label=display_name)

    plt.title("Validation Accuracy Across Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Validation Accuracy (%)")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        figure_dir / "validation_accuracy_comparison.png",
        dpi=300,
    )
    plt.close()

    # Final test confusion matrix
    checkpoint = checkpoints["bidirectional_lstm"]
    device = get_device()

    # create dataloaders
    _, _, test_loader, label_to_id, id_to_label = create_dataloaders(
        metadata_path=project_root / "data" / "preprocessed" / "metadata.csv",
        landmark_dir=project_root / "data" / "preprocessed" / "landmarks",
        batch_size=16,
        normalize=checkpoint.get("normalize", False),
    )

    if checkpoint["label_to_id"] != label_to_id:
        raise ValueError("Checkpoint label mapping does not match dataset.")

    # Recreate trained model
    model = ASLClassifier(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)

    # collect test predictions
    all_labels, all_predictions = collect_predictions(model, test_loader, device)

    class_ids = list(range(len(label_to_id)))
    class_names = [id_to_label[i] for i in class_ids]

    # Plot confusion matrix
    fig, ax = plt.subplots(figsize=(15, 13))

    ConfusionMatrixDisplay.from_predictions(
        all_labels,
        all_predictions,
        labels=class_ids,
        display_labels=class_names,
        xticks_rotation=90,
        cmap="Blues",
        ax=ax,
    )

    plt.title("BiLSTM Test Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        figure_dir / "bidirectional_lstm_test_confusion.png",
        dpi=300,
    )

    plt.close()


if __name__ == "__main__":
    main()
