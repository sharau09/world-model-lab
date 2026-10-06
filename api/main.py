# ============================================================
# WORLD-MODEL LAB - FASTAPI
# ============================================================

import sys
from pathlib import Path

# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# IMPORT LIBRARIES
# ============================================================

import joblib
import numpy as np
import pandas as pd
import torch

from fastapi import FastAPI
from pydantic import BaseModel


# ============================================================
# IMPORT PROJECT MODULES
# ============================================================

from environments.factory.config import (
    FEATURES,
    DEFAULT_SEQUENCE_LENGTH
)

from models.world_model import (
    WorldModel
)

from counterfactual.simulate import (
    run_counterfactual
)


# ============================================================
# CREATE FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="WORLD-MODEL LAB API",
    description="API for the World Model research project",
    version="1.0.0"
)


# ============================================================
# COUNTERFACTUAL REQUEST MODEL
# ============================================================

class CounterfactualRequest(BaseModel):

    load: float = -20

    cooling: float = 10

    lubrication: float = 0

    steps: int = 30


# ============================================================
# LOAD WORLD MODEL
# ============================================================

def load_artifacts():

    model_file = (
        PROJECT_ROOT
        / "artifacts"
        / "world_model.pt"
    )

    scaler_file = (
        PROJECT_ROOT
        / "artifacts"
        / "scaler.joblib"
    )

    # Check whether model files exist

    if (
        not model_file.exists()
        or not scaler_file.exists()
    ):
        return None, None

    # Load model checkpoint

    checkpoint = torch.load(
        model_file,
        map_location="cpu"
    )

    # Create model

    model = WorldModel(
        input_size=checkpoint["input_size"],
        hidden_size=checkpoint["hidden_size"]
    )

    # Load trained weights

    model.load_state_dict(
        checkpoint["model_state"]
    )

    # Evaluation mode

    model.eval()

    # Load scaler

    scaler = joblib.load(
        scaler_file
    )

    return model, scaler


# ============================================================
# HOME ENDPOINT
# ============================================================

@app.get("/")
def root():

    return {
        "project": "WORLD-MODEL LAB",
        "status": "running"
    }


# ============================================================
# HEALTH ENDPOINT
# ============================================================

@app.get("/health")
def health():

    model, scaler = load_artifacts()

    return {
        "api": "ok",
        "model_loaded": model is not None,
        "scaler_loaded": scaler is not None
    }


# ============================================================
# PREDICTION ENDPOINT
# ============================================================

@app.get("/predict")
def predict():

    # Load model

    model, scaler = load_artifacts()

    if model is None:

        return {
            "error": "World model not found. Train the model first."
        }

    # Dataset location

    data_file = (
        PROJECT_ROOT
        / "data"
        / "factory_trajectories.csv"
    )

    # Load dataset

    dataframe = pd.read_csv(
        data_file
    )

    # Select first episode

    episode = dataframe[
        dataframe["episode"]
        == dataframe["episode"].iloc[0]
    ]

    # Get latest sequence

    sequence = episode[
        FEATURES
    ].tail(
        DEFAULT_SEQUENCE_LENGTH
    ).to_numpy(
        dtype=np.float32
    )

    # Scale input

    scaled = scaler.transform(
        sequence
    )

    # Convert to PyTorch tensor

    x = torch.tensor(
        scaled[None],
        dtype=torch.float32
    )

    # Predict

    with torch.no_grad():

        prediction_scaled, latent = (
            model(x)
        )

    # Convert prediction back
    # to original scale

    prediction = (
        scaler.inverse_transform(
            prediction_scaled.numpy()
        )[0]
    )

    # Create response

    result = {}

    for feature, value in zip(
        FEATURES,
        prediction
    ):

        result[feature] = float(value)

    return result


# ============================================================
# COUNTERFACTUAL ENDPOINT
# ============================================================

@app.post("/counterfactual")
def counterfactual(
    request: CounterfactualRequest
):

    # Run simulation

    baseline, intervention = (
        run_counterfactual(

            load_change=request.load,

            cooling_change=request.cooling,

            lubrication_change=
                request.lubrication,

            steps=request.steps
        )
    )

    # Calculate changes

    delta = {}

    for key in baseline:

        if key == "time":
            continue

        delta[key] = (
            intervention[key]
            - baseline[key]
        )

    return {

        "baseline": baseline,

        "counterfactual": intervention,

        "delta": delta
    }