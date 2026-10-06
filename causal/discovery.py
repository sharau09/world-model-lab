from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx

from environments.factory.config import (
    FEATURES
)


DATA_FILE = Path(
    "data/factory_trajectories.csv"
)

OUTPUT_CSV = Path(
    "artifacts/temporal_relationships.csv"
)

OUTPUT_GRAPH = Path(
    "artifacts/discovered_graph.gexf"
)


def main():

    dataframe = pd.read_csv(
        DATA_FILE
    )

    records = []

    for source in FEATURES:

        for target in FEATURES:

            if source == target:
                continue

            correlations = []

            for _, group in dataframe.groupby(
                "episode"
            ):

                source_values = (
                    group[source].to_numpy()
                )

                target_values = (
                    group[target].to_numpy()
                )

                if len(source_values) > 1:

                    correlation = np.corrcoef(
                        source_values[:-1],
                        target_values[1:]
                    )[0, 1]

                    if np.isfinite(
                        correlation
                    ):

                        correlations.append(
                            correlation
                        )

            if correlations:

                score = float(
                    np.mean(
                        correlations
                    )
                )

                records.append({

                    "source":
                        source,

                    "target":
                        target,

                    "lag":
                        1,

                    "score":
                        score,

                    "absolute_score":
                        abs(score)
                })

    result = pd.DataFrame(
        records
    )

    result = result.sort_values(
        "absolute_score",
        ascending=False
    )

    OUTPUT_CSV.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result.to_csv(
        OUTPUT_CSV,
        index=False
    )

    graph = nx.DiGraph()

    strong_relationships = result[
        result["absolute_score"] >= 0.20
    ]

    for _, row in (
        strong_relationships.iterrows()
    ):

        graph.add_edge(
            row["source"],
            row["target"],
            weight=float(
                row["score"]
            ),
            lag=int(
                row["lag"]
            )
        )

    nx.write_gexf(
        graph,
        OUTPUT_GRAPH
    )

    print(
        result.head(20).to_string(
            index=False
        )
    )

    print()
    print(
        f"Saved: {OUTPUT_CSV}"
    )

    print(
        f"Saved: {OUTPUT_GRAPH}"
    )

    print()
    print(
        "Important: temporal dependency "
        "is not proof of causality."
    )


if __name__ == "__main__":
    main()