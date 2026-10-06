from environments.factory.simulator import (
    FactoryEnvironment
)


def run_counterfactual(
    load_change=-20,
    cooling_change=10,
    lubrication_change=0,
    steps=30
):

    baseline_environment = (
        FactoryEnvironment(seed=123)
    )

    intervention_environment = (
        FactoryEnvironment(seed=123)
    )

    baseline_environment.reset()

    intervention_environment.reset()

    action = {

        "load":
            load_change,

        "cooling":
            cooling_change,

        "lubrication":
            lubrication_change
    }

    baseline = None
    intervention = None

    for _ in range(steps):

        baseline = (
            baseline_environment.step()
        )

        intervention = (
            intervention_environment.step(
                action
            )
        )

        action = {

            "load": 0,

            "cooling": 0,

            "lubrication": 0
        }

    return (
        baseline,
        intervention
    )


def main():

    baseline, intervention = (
        run_counterfactual()
    )

    print()
    print(
        "COUNTERFACTUAL RESULT"
    )

    print(
        "-" * 70
    )

    for key in baseline:

        if key == "time":
            continue

        baseline_value = (
            baseline[key]
        )

        intervention_value = (
            intervention[key]
        )

        delta = (
            intervention_value
            - baseline_value
        )

        print(
            f"{key:18s} "
            f"baseline="
            f"{baseline_value:10.3f} "
            f"counterfactual="
            f"{intervention_value:10.3f} "
            f"delta="
            f"{delta:10.3f}"
        )


if __name__ == "__main__":
    main()