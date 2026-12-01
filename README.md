# World Model Lab — Synthetic Factory Dynamics

An experimental sequence-modeling project built around a custom synthetic factory simulator. It generates episodes of machine-like sensor states, trains a recurrent next-state predictor, explores variable relationships, and demonstrates counterfactual-style interventions inside the same simulator.

## Current implementation
- Synthetic factory environment with temperature, pressure, load, vibration, cooling, lubrication, humidity and machine-health variables.
- Reproducible multi-episode dataset generator.
- Sequence-to-next-state neural model implemented in PyTorch.
- Episode-disjoint train/test split and training-only scaler fitting in the training script.
- Evaluation metrics and dashboard/API modules for exploring generated trajectories and experiments.

## Generate data and train
Run from the repository root:
```bash
pip install -r requirements.txt
python -m data.generate_dataset
python -m models.train
```

The model and scaler are written to `artifacts/`. The training script requires at least two distinct episodes and holds out complete episodes for evaluation.

## Important research limitations
The environment is a hand-authored synthetic simulator. The model learns to predict its generated dynamics; it has not been validated against real industrial telemetry or a physical process. The causal discovery and counterfactual modules are exploratory analyses, not proof of causal relationships. Test error on simulator episodes is not evidence of real-world predictive performance. Describe this as a synthetic world-modeling experiment rather than a deployed autonomous world-intelligence system.

## Stack
Python · PyTorch · Pandas · NumPy · scikit-learn · FastAPI · Streamlit

## Author
**Sharau Jagtap** · [GitHub](https://github.com/sharau09)
