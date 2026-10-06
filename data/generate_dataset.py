import pandas as pd

from environments.factory.simulator import FactoryEnvironment


env = FactoryEnvironment(seed=42)

rows = []

for episode in range(100):

    env.reset()

    for step in range(500):

        state = env.step()

        state["episode"] = episode

        rows.append(state)


df = pd.DataFrame(rows)

df.to_csv(
    "data/factory_trajectories.csv",
    index=False
)

print("Dataset created!")

print(df.head())

print("Shape:", df.shape)