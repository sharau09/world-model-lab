from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import torch

from sklearn.preprocessing import (
    StandardScaler
)

from torch import nn

from torch.utils.data import (
    DataLoader,
    TensorDataset
)

from models.world_model import (
    WorldModel
)

from environments.factory.config import (
    FEATURES,
    DEFAULT_SEQUENCE_LENGTH
)


DATA_FILE = Path(
    "data/factory_trajectories.csv"
)

ARTIFACTS = Path(
    "artifacts"
)

EPOCHS = 10
BATCH_SIZE = 128
LEARNING_RATE = 1e-3


def build_sequences(
    dataframe,
    sequence_length
):

    X = []
    y = []

    for _, group in dataframe.groupby(
        "episode"
    ):

        values = group[
            FEATURES
        ].to_numpy(
            dtype=np.float32
        )

        for i in range(
            sequence_length,
            len(values)
        ):

            X.append(
                values[
                    i - sequence_length:i
                ]
            )

            y.append(
                values[i]
            )

    return (
        np.asarray(
            X,
            dtype=np.float32
        ),
        np.asarray(
            y,
            dtype=np.float32
        )
    )


def main():

    ARTIFACTS.mkdir(
        parents=True,
        exist_ok=True
    )

    dataframe = pd.read_csv(
        DATA_FILE
    )

    X_raw, y_raw = build_sequences(
        dataframe,
        DEFAULT_SEQUENCE_LENGTH
    )

    scaler = StandardScaler()

    flattened = X_raw.reshape(
        -1,
        len(FEATURES)
    )

    scaler.fit(
        flattened
    )

    X = scaler.transform(
        flattened
    ).reshape(
        X_raw.shape
    ).astype(
        np.float32
    )

    y = scaler.transform(
        y_raw
    ).astype(
        np.float32
    )

    split = int(
        0.8 * len(X)
    )

    X_train = X[:split]
    X_test = X[split:]

    y_train = y[:split]
    y_test = y[split:]

    train_dataset = TensorDataset(
        torch.tensor(X_train),
        torch.tensor(y_train)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    model = WorldModel(
        input_size=len(FEATURES),
        hidden_size=128
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    criterion = nn.MSELoss()

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0.0

        for xb, yb in train_loader:

            optimizer.zero_grad()

            prediction, _ = model(xb)

            loss = criterion(
                prediction,
                yb
            )

            loss.backward()

            optimizer.step()

            total_loss += (
                loss.item()
                * len(xb)
            )

        average_loss = (
            total_loss
            / len(train_dataset)
        )

        print(
            f"Epoch "
            f"{epoch + 1:02d}/{EPOCHS} "
            f"| "
            f"train_loss="
            f"{average_loss:.6f}"
        )

    model.eval()

    with torch.no_grad():

        predictions, _ = model(
            torch.tensor(X_test)
        )

        test_loss = criterion(
            predictions,
            torch.tensor(y_test)
        ).item()

    print(
        f"Test MSE: {test_loss:.6f}"
    )

    torch.save(
        {
            "model_state":
                model.state_dict(),

            "input_size":
                len(FEATURES),

            "hidden_size":
                128,

            "sequence_length":
                DEFAULT_SEQUENCE_LENGTH,

            "features":
                FEATURES
        },

        ARTIFACTS /
        "world_model.pt"
    )

    joblib.dump(
        scaler,
        ARTIFACTS /
        "scaler.joblib"
    )

    metadata = {

        "features":
            FEATURES,

        "sequence_length":
            DEFAULT_SEQUENCE_LENGTH,

        "test_mse_scaled":
            test_loss
    }

    (
        ARTIFACTS /
        "metadata.json"
    ).write_text(
        json.dumps(
            metadata,
            indent=2
        )
    )

    print(
        "World model saved."
    )


if __name__ == "__main__":
    main()