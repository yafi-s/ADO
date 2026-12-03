"""Public NumPy replay API. Model backends are loaded only by the policy runner."""
from importlib import import_module


_MODULES = {
    "MapPack": "data", "Scenario": "data", "ScenarioBank": "data",
    "BatchedFollower": "dynamics", "ResponseModel": "dynamics", "TableResponse": "dynamics",
    "FittedResponse": "dynamics", "load_response": "dynamics",
    "ReplayEnv": "env", "StartPool": "env", "StepResult": "env", "combine_reward": "scoring",
}
__all__ = tuple(_MODULES)


def __getattr__(name):
    # Importing the package for a CLI should not initialize numeric backends
    # before its CPU thread settings have been applied.
    if name not in _MODULES:
        raise AttributeError(name)
    value = getattr(import_module("." + _MODULES[name], __name__), name)
    globals()[name] = value
    return value
