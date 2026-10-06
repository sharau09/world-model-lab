import subprocess
import sys


def run(command):

    print()
    print("=" * 70)

    print(
        "RUNNING:",
        " ".join(command)
    )

    print(
        "=" * 70
    )

    subprocess.run(
        [
            sys.executable,
            "-m",
            *command
        ],
        check=True
    )


def main():

    # 1. Generate dataset

    run([
        "data.generate_dataset"
    ])


    # 2. Train baseline model

    run([
        "models.baseline"
    ])


    # 3. Train world model

    run([
        "models.train"
    ])


    # 4. Make prediction

    run([
        "models.predict"
    ])


    # 5. Discover temporal relationships

    run([
        "causal.discovery"
    ])


    # 6. Run counterfactual

    run([
        "counterfactual.simulate"
    ])


    # 7. Evaluate model

    run([
        "evaluation.metrics"
    ])


    print()
    print("=" * 70)

    print(
        "WORLD-MODEL LAB PIPELINE COMPLETE"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()