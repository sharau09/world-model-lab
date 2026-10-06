import torch

from torch import nn


class WorldModel(nn.Module):

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128
    ):

        super().__init__()

        self.encoder = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True
        )

        self.predictor = nn.Sequential(

            nn.Linear(
                hidden_size,
                128
            ),

            nn.ReLU(),

            nn.Linear(
                128,
                input_size
            )
        )

    def forward(self, x):

        _, hidden = self.encoder(x)

        latent = hidden[-1]

        prediction = self.predictor(
            latent
        )

        return prediction, latent