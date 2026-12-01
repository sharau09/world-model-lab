# World Model Lab — Learning Synthetic Factory Dynamics

An experimental world-modeling project that generates simulated industrial sensor trajectories and trains a sequence model to predict future states. It provides a controlled sandbox for exploring temporal prediction, interventions and evaluation in a synthetic environment.

## Research questions
- Can a sequence model learn next-step dynamics from simulated machine states?
- How does prediction error change across held-out simulation episodes?
- How do selected interventions change trajectories inside the simulator?
- Which sensor variables move together under the simulator's rules?

## Current implementation
- Hand-authored synthetic factory environment.
- Multi-episode sensor-data generation.
- PyTorch sequence-to-next-state model.
- Episode-disjoint train/test evaluation and training-only scaler fitting.
- Evaluation, experiment, API and dashboard modules.
- Exploratory causal and counterfactual analyses within the simulated system.

## Generate data and train
From the repository root:
```bash
git clone https://github.com/sharau09/world-model-lab.git
cd world-model-lab
python -m venv .venv
```
Activate the environment and install dependencies:
```bash
pip install -r requirements.txt
python -m data.generate_dataset
python -m models.train
```
Model and scaler artifacts are written under `artifacts/`. The training pipeline requires multiple distinct episodes so that complete episodes can be held out.

## Tech
Python · PyTorch · Pandas · NumPy · scikit-learn · FastAPI · Streamlit

## Research limitations
The environment is a hand-authored synthetic simulator. The model learns that simulator's generated dynamics; it has not been validated against real industrial telemetry or a physical process. Causal discovery and counterfactual modules are exploratory and do not establish real-world causality. Held-out simulator performance is not evidence of industrial deployment readiness.

## Future work
Evaluate against appropriately licensed real sensor data, compare against persistence and classical forecasting baselines, quantify uncertainty, document interventions precisely and add reproducible experiment reports.

## Author
**Sharau Jagtap** · [GitHub](https://github.com/sharau09)
