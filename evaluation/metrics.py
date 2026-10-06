from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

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


def main():

    dataframe = pd.read_csv(
        DATA_FILE
    )

    checkpoint = torch.load(
        "artifacts/world_model.pt",
        map_location="cpu"
    )

    model = WorldModel(
        checkpoint["input_size"],
        checkpoint["hidden_size"]
    )

    model.load_state_dict(
        checkpoint["model_state"]
    )

    model.eval()

    scaler = joblib.load(
        "artifacts/scaler.joblib"
    )

    true_values = []
    predictions = []

    for _, group in dataframe.groupby(
        "episode"
    ):

        values = group[
            FEATURES
        ].to_numpy(
            dtype=np.float32
        )

        if len(values) <= (
            DEFAULT_SEQUENCE_LENGTH
        ):
            continue

        sequence = values[
            -DEFAULT_SEQUENCE_LENGTH - 1:-1
        ]

        target = values[-1]

        scaled = scaler.transform(
            sequence
        )

        x = torch.tensor(
            scaled[None],
            dtype=torch.float32
        )

        with torch.no_grad():

            predicted_scaled, _ = (
                model(x)
            )

        predicted = (
            scaler.inverse_transform(
                predicted_scaled.numpy()
            )[0]
        )

        true_values.append(
            target
        )

        predictions.append(
            predicted
        )

    y_true = np.asarray(
        true_values
    )

    y_pred = np.asarray(
        predictions
    )

    print()
    print(
        "WORLD MODEL EVALUATION"
    )

    print(
        "=" * 70
    )

    for i, feature in enumerate(
        FEATURES
    ):

        mae = mean_absolute_error(
            y_true[:, i],
            y_pred[:, i]
        )

        rmse = (
            mean_squared_error(
                y_true[:, i],
                y_pred[:, i]
            ) ** 0.5
        )

        r2 = r2_score(
            y_true[:, i],
            y_pred[:, i]
        )

        print(
            f"{feature:18s} "
            f"MAE={mae:.4f} "
            f"RMSE={rmse:.4f} "
            f"R2={r2:.4f}"
        )


if __name__ == "__main__":
    main()