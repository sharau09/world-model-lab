from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from environments.factory.config import (
    FEATURES,
    DEFAULT_SEQUENCE_LENGTH
)

from models.world_model import (
    WorldModel
)


DATA_FILE = Path(
    "data/factory_trajectories.csv"
)

MODEL_FILE = Path(
    "artifacts/world_model.pt"
)

SCALER_FILE = Path(
    "artifacts/scaler.joblib"
)


def load_model():

    checkpoint = torch.load(
        MODEL_FILE,
        map_location="cpu"
    )

    model = WorldModel(
        input_size=
            checkpoint["input_size"],

        hidden_size=
            checkpoint["hidden_size"]
    )

    model.load_state_dict(
        checkpoint["model_state"]
    )

    model.eval()

    scaler = joblib.load(
        SCALER_FILE
    )

    return model, scaler


def main():

    dataframe = pd.read_csv(
        DATA_FILE
    )

    model, scaler = load_model()

    first_episode = dataframe[
        dataframe["episode"]
        == dataframe["episode"].iloc[0]
    ]

    sequence = first_episode[
        FEATURES
    ].tail(
        DEFAULT_SEQUENCE_LENGTH
    ).to_numpy(
        dtype=np.float32
    )

    scaled = scaler.transform(
        sequence
    )

    x = torch.tensor(
        scaled[None],
        dtype=torch.float32
    )

    with torch.no_grad():

        prediction_scaled, latent = (
            model(x)
        )

    prediction = (
        scaler.inverse_transform(
            prediction_scaled.numpy()
        )[0]
    )

    print()
    print(
        "NEXT STATE PREDICTION"
    )

    print(
        "-" * 50
    )

    for name, value in zip(
        FEATURES,
        prediction
    ):

        print(
            f"{name:18s}: "
            f"{value:.4f}"
        )

    print()

    print(
        "Latent vector size:",
        latent.shape[-1]
    )


if __name__ == "__main__":
    main()