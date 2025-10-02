import torch
import torch.nn as nn


class LSTM_ASR(nn.Module):
    def __init__(self, feature_type="discrete", input_size=256, hidden_size=256, num_layers=2,
                 output_size=28, dropout=0.2, bidirectional=True):
        """
        LSTM-based speech recognition model

        Args:
            feature_type (str): Type of input features ('quantized' or 'mfcc')
            input_size (int): Input feature dimension
            hidden_size (int): LSTM hidden state dimension
            num_layers (int): Number of LSTM layers
            output_size (int): Number of output classes (letters + special tokens)
            dropout (float): Dropout probability
        """
        super().__init__()
        assert feature_type in ['discrete', 'mfcc']
        if feature_type == 'discrete':
            self.embedding = nn.Embedding(input_size, hidden_size)
        else:
            self.embedding = nn.Linear(40, hidden_size) # hard set size for mfcc
        self.lstm = nn.LSTM(hidden_size, hidden_size, num_layers, dropout=dropout, batch_first=True, bidirectional=bidirectional)

        if bidirectional:

            self.output = nn.Linear(hidden_size * 2, output_size)
        else:
            self.output = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        #print("input shape:", x.shape)
        x = self.embedding(x)
        #print("embedding shape:", x.shape)
        x, _ = self.lstm(x)
        #print("lstm shape:", x.shape)
        x = self.output(x)
        #print("output shape:", x.shape)
        x = nn.functional.log_softmax(x, dim=-1)
        return x


