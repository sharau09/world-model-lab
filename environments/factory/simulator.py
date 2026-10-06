import numpy as np


class FactoryEnvironment:
    """
    Synthetic industrial environment.

    The AI sees observations from this environment,
    but it does not receive the equations used to
    generate the observations.
    """

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.temperature = 50.0
        self.pressure = 5.0
        self.machine_load = 50.0
        self.vibration = 0.2
        self.cooling = 50.0
        self.lubrication = 50.0
        self.humidity = 50.0
        self.machine_health = 100.0
        self.time = 0

        return self._get_state()

    def step(self, action=None):

        action = action or {}

        self.machine_load += float(
            action.get("load", 0.0)
        )

        self.cooling += float(
            action.get("cooling", 0.0)
        )

        self.lubrication += float(
            action.get("lubrication", 0.0)
        )

        self.machine_load = np.clip(
            self.machine_load,
            0,
            100
        )

        self.cooling = np.clip(
            self.cooling,
            0,
            100
        )

        self.lubrication = np.clip(
            self.lubrication,
            0,
            100
        )

        temperature_noise = self.rng.normal(
            0,
            0.5
        )

        pressure_noise = self.rng.normal(
            0,
            0.1
        )

        vibration_noise = self.rng.normal(
            0,
            0.1
        )

        # Hidden rule:
        # Machine load increases temperature.
        # Cooling decreases temperature.
        self.temperature += (
            0.08 * self.machine_load
            - 0.06 * self.cooling
            + temperature_noise
        )

        # Hidden pressure relationship.
        self.pressure += (
            0.02 * self.machine_load
            - 0.01 * self.cooling
            + pressure_noise
        )

        # Hidden vibration relationship.
        self.vibration += (
            0.02 * self.machine_load
            + 0.03 * self.temperature
            - 0.02 * self.lubrication
            + vibration_noise
        )

        # Hidden machine-health relationship.
        degradation = (
            0.01 * max(self.temperature, 0)
            + 0.03 * max(self.vibration, 0)
            - 0.01 * self.lubrication
        )

        self.machine_health -= max(
            degradation,
            0
        )

        self.temperature = np.clip(
            self.temperature,
            0,
            150
        )

        self.pressure = np.clip(
            self.pressure,
            0,
            20
        )

        self.vibration = max(
            self.vibration,
            0
        )

        self.machine_health = np.clip(
            self.machine_health,
            0,
            100
        )

        self.time += 1

        return self._get_state()

    def _get_state(self):

        return {
            "time": self.time,
            "temperature": float(self.temperature),
            "pressure": float(self.pressure),
            "machine_load": float(self.machine_load),
            "vibration": float(self.vibration),
            "cooling": float(self.cooling),
            "lubrication": float(self.lubrication),
            "humidity": float(self.humidity),
            "machine_health": float(
                self.machine_health
            ),
        }