from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from models.world_model import WorldModel
from environments.factory.config import FEATURES, DEFAULT_SEQUENCE_LENGTH

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / 'data' / 'factory_trajectories.csv'
ARTIFACTS = ROOT / 'artifacts'
EPOCHS, BATCH_SIZE, LEARNING_RATE = 10, 128, 1e-3

def build_sequences(dataframe, sequence_length):
    inputs, targets = [], []
    for _, group in dataframe.groupby('episode', sort=False):
        values = group[FEATURES].to_numpy(dtype=np.float32)
        for index in range(sequence_length, len(values)):
            inputs.append(values[index-sequence_length:index])
            targets.append(values[index])
    if not inputs:
        raise ValueError('Not enough rows per episode to build training sequences.')
    return np.asarray(inputs, dtype=np.float32), np.asarray(targets, dtype=np.float32)

def main():
    if not DATA_FILE.is_file():
        raise FileNotFoundError(f'Missing {DATA_FILE}. Run python -m data.generate_dataset first.')
    frame = pd.read_csv(DATA_FILE)
    required = {'episode', *FEATURES}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f'Dataset is missing columns: {sorted(missing)}')
    episodes = list(pd.unique(frame['episode']))
    if len(episodes) < 2:
        raise ValueError('At least two distinct episodes are required for episode-disjoint evaluation.')
    split_at = max(1, min(len(episodes)-1, int(len(episodes)*0.8)))
    train_ids, test_ids = set(episodes[:split_at]), set(episodes[split_at:])
    train_frame = frame[frame.episode.isin(train_ids)]
    test_frame = frame[frame.episode.isin(test_ids)]
    X_train_raw, y_train_raw = build_sequences(train_frame, DEFAULT_SEQUENCE_LENGTH)
    X_test_raw, y_test_raw = build_sequences(test_frame, DEFAULT_SEQUENCE_LENGTH)

    scaler = StandardScaler()
    scaler.fit(train_frame[FEATURES].to_numpy(dtype=np.float32))
    def scale(X, y):
        X_scaled = scaler.transform(X.reshape(-1, len(FEATURES))).reshape(X.shape).astype(np.float32)
        y_scaled = scaler.transform(y).astype(np.float32)
        return X_scaled, y_scaled
    X_train, y_train = scale(X_train_raw, y_train_raw)
    X_test, y_test = scale(X_test_raw, y_test_raw)

    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    model = WorldModel(input_size=len(FEATURES), hidden_size=128)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()
    for epoch in range(EPOCHS):
        model.train(); total = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            prediction, _ = model(xb)
            loss = criterion(prediction, yb)
            loss.backward(); optimizer.step()
            total += loss.item() * len(xb)
        print(f'Epoch {epoch+1:02d}/{EPOCHS} | train_loss={total/len(train_ds):.6f}')

    model.eval()
    with torch.no_grad():
        predictions, _ = model(torch.tensor(X_test))
        test_mse = criterion(predictions, torch.tensor(y_test)).item()
    print(f'Episode-disjoint test MSE (scaled): {test_mse:.6f}')
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    torch.save({'model_state': model.state_dict(), 'input_size': len(FEATURES), 'hidden_size': 128,
                'sequence_length': DEFAULT_SEQUENCE_LENGTH, 'features': FEATURES}, ARTIFACTS/'world_model.pt')
    joblib.dump(scaler, ARTIFACTS/'scaler.joblib')
    metadata = {'features': FEATURES, 'sequence_length': DEFAULT_SEQUENCE_LENGTH,
                'train_episode_count': len(train_ids), 'test_episode_count': len(test_ids),
                'test_mse_scaled_episode_disjoint': test_mse,
                'note': 'Synthetic simulator data; episode-disjoint holdout. Not evidence of real factory performance.'}
    (ARTIFACTS/'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('World model artifacts saved.')

if __name__ == '__main__':
    main()
