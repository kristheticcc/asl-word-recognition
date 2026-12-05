# ASL Word Recognition

A machine learning system for recognizing isolated American Sign Language (ASL) words from video recordings using hand landmark extraction and recurrent neural networks.

Developed as a final project for CS 171 - Introduction to Machine Learning at San José State University.

## Project Overview

This project investigates how temporal deep learning models can recognize ASL words by analyzing hand movements across video frames. Given an input video, the system predicts one of 26 predefined ASL words.

Instead of training directly on raw video pixels, the system uses MediaPipe to extract hand landmarks, reducing the dimensionality of the input while retaining information about hand gestures and movements.

Four model experiments were conducted to investigate the effects of landmark normalization, extended training, checkpoint selection, and bidirectional sequence processing.

## Dataset

The project uses the WLASL (Word-Level American Sign Language) dataset.

- Original dataset: 2,000 word classes and 21,083 video instances
- Locally available videos: 11,980
- Selected vocabulary: 26 word classes
- Selected videos: 345
- Dataset partitioning: Original WLASL splits

| Split | Videos |
|---|---:|
| Training | 241 |
| Validation | 61 |
| Testing | 43 |
| Total | 345 |

Classes were selected based on video availability, signer diversity, and representation across the dataset splits.

### Selected Vocabulary

accident, basketball, before, bowling, call, candy, change, cold, computer, cool, cousin, dark, drink, go, help, last, pizza, shirt, short, tall, thanksgiving, thin, trade, what, who, yes.

## System Pipeline

1. Load ASL video recordings using OpenCV.
2. Extract hand landmarks from each video frame using MediaPipe.
3. Store landmark sequences as NumPy arrays.
4. Apply landmark normalization when enabled.
5. Prepare variable-length sequences using PyTorch Dataset and DataLoader.
6. Train LSTM-based classification models.
7. Select the best-performing model using validation accuracy.
8. Evaluate the selected model on the held-out test set.

## Data Preprocessing

MediaPipe extracts up to two hands per video frame, with 21 landmarks per hand and three coordinate values per landmark.

Each processed video has the shape:

`(num_frames, 2, 21, 3)`

Each frame is flattened into a 126-dimensional feature vector. Missing hand detections are represented using zero-filled landmark slots.

Since videos have different durations, sequences are padded during batch creation. PyTorch's `pack_padded_sequence` allows the LSTM to process valid frames without treating padding as meaningful input.

### Landmark Normalization

To reduce variation caused by hand position and scale, normalization is performed independently for each video.

- Center landmarks using the mean position of detected wrists.
- Scale coordinates using the median wrist-to-middle-finger MCP distance.
- Preserve zero-filled slots for missing hand detections.

A shared center and scale are applied across the video to preserve relative hand movements over time.

## Model Architecture

The system uses Long Short-Term Memory (LSTM) networks for temporal sequence classification.

The final model consists of:

- Input size: 126 features per frame
- Hidden size: 128
- Bidirectional LSTM
- Concatenated forward and backward hidden states
- Fully connected classification layer
- Output size: 26 classes
- Loss function: Cross-Entropy Loss
- Optimizer: Adam

The bidirectional architecture processes sequences in both temporal directions, allowing classification to incorporate information from the entire recorded gesture.

## Experimental Results

### Validation Performance

| Model | Epochs | Validation Accuracy |
|---|---:|---:|
| Baseline LSTM | 20 | 9.84% |
| Normalized LSTM | 20 | 24.59% |
| Improved LSTM | 50 | 34.43% |
| Bidirectional LSTM | 50 | 45.90% |

The final BiLSTM achieved a validation accuracy improvement of 36.06 percentage points over the baseline LSTM.

The experiments represent progressive model development rather than a fully controlled ablation study.

![Model Comparison](results/figures/model_comparison.png)

### Training Performance

The improved LSTM achieved its highest validation accuracy at epoch 44, while the BiLSTM achieved its highest validation accuracy at epoch 28.

The best-performing checkpoint was retained instead of using the weights from the final training epoch.

![Improved LSTM Loss](results/figures/improved_lstm_loss.png)

![Bidirectional LSTM Loss](results/figures/bidirectional_lstm_loss.png)

![Validation Accuracy Comparison](results/figures/validation_accuracy_comparison.png)

### Final Test Performance

The BiLSTM was selected based on validation performance and evaluated on the held-out test set.

| Metric | Result |
|---|---:|
| Test Accuracy | 30.23% |
| Macro Precision | 0.30 |
| Macro Recall | 0.37 |
| Macro F1-Score | 0.30 |
| Weighted F1-Score | 0.27 |
| Correct Predictions | 13/43 |
| Uniform Random Guessing Accuracy | 3.85% |

The difference between validation and test accuracy indicates limitations in the model's generalization performance.

![Test Confusion Matrix](results/figures/bidirectional_lstm_test_confusion.png)

## Technology Stack

- Python 3.12
- PyTorch
- MediaPipe
- OpenCV
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Jupyter Notebook
- uv

Training and evaluation support Apple Metal Performance Shaders (MPS) and CPU execution.

## Project Structure

```text
asl-word-recognition/
├── data/
│   ├── raw/
│   ├── metadata/
│   └── preprocessed/
├── models/
│   └── hand_landmarker.task
├── notebooks/
├── src/
│   ├── data/
│   │   ├── video_loader.py
│   │   ├── landmark_extractor.py
│   │   └── dataset.py
│   ├── models/
│   │   └── lstm.py
│   ├── generate_dataset.py
│   ├── validate_dataset.py
│   ├── train.py
│   ├── evaluate.py
│   └── visualize.py
├── results/
│   ├── checkpoints/
│   └── figures/
├── pyproject.toml
├── uv.lock
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/kristheticcc/asl-word-recognition.git
cd asl-word-recognition
```

Install project dependencies using uv:

```bash
uv sync
```

## Dataset Preparation

Raw video files and generated landmark arrays are excluded from version control.

Obtain the WLASL videos corresponding to the selected dataset metadata and place them in:

```text
data/raw/videos/
```

Generate the landmark dataset:

```bash
uv run python -m src.generate_dataset
```

Validate the generated dataset:

```bash
uv run python -m src.validate_dataset
```

The processed landmark sequences are stored in:

```text
data/preprocessed/landmarks/
```

## Model Training

Train the improved unidirectional LSTM:

```bash
uv run python -m src.train --normalize --epochs 50 --checkpoint improved_lstm.pth
```

Train the bidirectional LSTM:

```bash
uv run python -m src.train --normalize --bidirectional --epochs 50 --checkpoint bidirectional_lstm.pth
```

The training script saves model weights, architecture configuration, label mappings, preprocessing settings, and training metrics in the checkpoint directory.

## Model Evaluation

Evaluate the final model on the validation set:

```bash
uv run python -m src.evaluate --checkpoint bidirectional_lstm.pth --split val
```

Evaluate the final model on the test set:

```bash
uv run python -m src.evaluate --checkpoint bidirectional_lstm.pth --split test
```

The evaluation script reports accuracy, confusion matrix, precision, recall, and F1-score.

## Generate Visualizations

```bash
uv run python -m src.visualize
```

Generated figures are saved in `results/figures/`.

## Limitations

- Limited training data across the 26 selected classes.
- Incomplete availability of videos from the original WLASL dataset.
- Hand landmark extraction may be affected by occlusion, motion blur, and missed detections.
- The model does not incorporate facial expressions or body pose.
- Signer overlap between dataset splits prevents conclusions about completely unseen-signer generalization.
- Small validation and test sets make performance estimates sensitive to individual predictions.
- Independently generated landmark datasets may introduce reproducibility differences.
- The system recognizes isolated words rather than continuous ASL sentences.

## Future Improvements

- Expand the dataset and supported vocabulary.
- Incorporate facial and body pose landmarks.
- Apply temporal and spatial data augmentation.
- Improve hand tracking consistency.
- Investigate regularization techniques to reduce overfitting.
- Explore attention-based and Transformer architectures.
- Evaluate performance using signer-independent dataset splits.

## References

- [WLASL Dataset](https://github.com/dxli94/WLASL)
- [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)

## Acknowledgments

Developed as part of the CS 171 Machine Learning course at San José State University. This project uses the WLASL dataset and MediaPipe hand landmark detection for academic research and experimentation.

## Contributors

- [Krish Makwana](https://github.com/kristheticcc)
- [Ethan De Souza](https://github.com/Ethan004-Code)