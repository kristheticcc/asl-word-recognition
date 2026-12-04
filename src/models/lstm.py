# Imports
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence
import torch


class ASLClassifier(nn.Module):
    """
    LSTM classifier for ASL landmark sequences.
    """

    def __init__(
        self,
        input_size: int = 126,
        hidden_size: int = 128,
        num_classes: int = 26,
        bidirectional: bool = False,
    ):
        super().__init__()

        self.bidirectional = bidirectional

        # Processes the sequence of video frames.
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=bidirectional,
        )

        # Converts the final hidden state into class scores.
        self.fc = nn.Linear(
            hidden_size * 2 if bidirectional else hidden_size,
            num_classes,
        )

    def forward(self, videos, lengths):
        """
        videos shape:
            (batch_size, frames, 126)

        lengths:
            Original frame count for each video.
        """

        # Ignore zero-padding when processing the sequences.
        packed_videos = pack_padded_sequence(
            videos,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )

        # Get the final hidden state from the LSTM.
        _, (hidden, _) = self.lstm(packed_videos)

        # If we're using bidirectional lstm
        if self.bidirectional:
            final_hidden = torch.cat(
                (hidden[-2], hidden[-1]),
                dim=1
            )
        else:
            final_hidden = hidden[-1]

        # Use the final hidden state to predict the ASL class.
        output = self.fc(final_hidden)

        return output