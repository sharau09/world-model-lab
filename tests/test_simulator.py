from environments.factory.simulator import (
    FactoryEnvironment
)


def test_reset_returns_state():

    environment = FactoryEnvironment()

    state = environment.reset()

    assert state["time"] == 0

    assert state["temperature"] == 50.0

    assert state["machine_health"] == 100.0


def test_step_advances_time():

    environment = FactoryEnvironment()

    environment.reset()

    state = environment.step()

    assert state["time"] == 1


def test_action_changes_load():

    environment = FactoryEnvironment()

    environment.reset()

    before = environment.machine_load

    environment.step({
        "load": 10
    })

    assert (
        environment.machine_load
        > before
    )