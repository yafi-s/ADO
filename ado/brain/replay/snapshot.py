"""Portable replay state. The immutable bank, map and derived indexes stay in the environment."""
from dataclasses import asdict, fields
from hashlib import sha256
import inspect
import json
import marshal
from types import ModuleType

import numpy as np

from .dynamics import FittedResponse, TableResponse


_VERSION = 3
_SLOT_ARRAYS = ("scenario_ids", "ticks", "start_ticks", "elapsed_ticks", "warmup_remaining",
                "ego", "station", "nearest_gap_m")
_CONTACT_ARRAYS = ("keys", "last", "ignore", "count")
_TRACK_ARRAYS = ("kind", "ident", "tick", "pose")
_FOLLOWER_ARRAYS = ("carry", "steer")
_STATE_FIELDS = {"version", "setup", "slots", "response_state", "follower", "contacts", "tracks",
                 "slow_tick", "seen_history", "recorded_approaches", "last_events", "last_gap_m", "release_events",
                 "timings", "rng", "sampler_state"}


def _copy(value):
    """Detach arrays, normalize scalar keys, and prevent embedding arbitrary objects."""
    if isinstance(value, np.ndarray) and not value.dtype.hasobject:
        return value.copy()
    if isinstance(value, np.generic):
        return _copy(value.item())
    if isinstance(value, dict):
        return {_copy(k): _copy(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_copy(v) for v in value)
    if value is None or type(value) in (int, float, str, bool, bytes):
        return value
    raise ValueError(f"unsupported replay snapshot value {type(value).__name__}")


def _hash_field(digest, name, value):
    """Hash contiguous capture arrays directly, without a second copy of the bank."""
    if isinstance(value, np.ndarray):
        header = [name, value.dtype.str, value.shape]
        digest.update(json.dumps(header).encode() + b"\n")
        if value.size:
            digest.update(np.ascontiguousarray(value).data)
    else:
        digest.update(json.dumps([name, value], sort_keys=True).encode() + b"\n")


def _input_ids(env):
    if env._snapshot_inputs is None:
        bank, town = sha256(), sha256()
        for scenario in env.bank.scenarios:
            _hash_field(bank, "scenario", scenario.path.name)
            for field in fields(scenario):
                if field.init and field.name != "path":
                    _hash_field(bank, field.name, getattr(scenario, field.name))
        for field in fields(env.scorer.map):
            _hash_field(town, field.name, getattr(env.scorer.map, field.name))
        env._snapshot_inputs = (bank.hexdigest(), town.hexdigest())
    return env._snapshot_inputs


def _json_id(value):
    """Stable identity for small configuration objects, including fitted tables."""
    def encode(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(type(item).__name__)
    return sha256(json.dumps(value, sort_keys=True, default=encode, allow_nan=False).encode()).hexdigest()


def _component_id(component):
    kind = type(component)
    definition = component if inspect.isfunction(component) else kind
    name = (definition.__module__, definition.__qualname__)
    if kind is TableResponse:
        return (*name, _json_id(asdict(component)))
    if kind is FittedResponse:
        return (*name, _json_id((component.car, component._params)))
    if callable(getattr(component, "snapshot_key", None)):
        return (*name, _json_id(component.snapshot_key()))
    raise ValueError(f"{kind.__name__} must provide snapshot_key() identifying its configuration")


def _sampler_id(sampler):
    if sampler is None or isinstance(sampler, str):
        return sampler
    saves = callable(getattr(sampler, "snapshot", None))
    if saves != callable(getattr(sampler, "restore", None)):
        raise ValueError("a stateful sampler must implement both snapshot() and restore(state)")
    if hasattr(sampler, "snapshot_key"):
        return (_component_id(sampler), saves)
    if not inspect.isfunction(sampler) or saves:
        raise ValueError("custom sampler objects require snapshot_key()")
    # A plain function is a declaration of purity: it must draw randomness
    # only from the supplied generator. Capture its immutable parameters.
    bindings = inspect.getclosurevars(sampler)
    def constant(value):
        if value is None or type(value) in (str, int, float, bool):
            return value
        if isinstance(value, tuple):
            return tuple(constant(item) for item in value)
        if isinstance(value, ModuleType):
            return value.__name__
        raise ValueError("sampler captures external state; provide snapshot_key() and snapshot()/restore()")

    config = dict(defaults=constant(sampler.__defaults__),
                  keywords={k: constant(v) for k, v in (sampler.__kwdefaults__ or {}).items()},
                  bindings={k: constant(v) for k, v in {**bindings.globals, **bindings.nonlocals}.items()})
    code = sampler.__code__.replace(co_filename="")
    return (sampler.__module__, sampler.__qualname__, sha256(marshal.dumps(code)).hexdigest(), _json_id(config))


def _setup(env):
    bank, town = _input_ids(env)
    return dict(bank=bank, map=town, batch_size=env.batch_size, episode_ticks=env.episode_ticks,
                warmup_ticks=env.warmup_ticks, split=env.split, pass_v2=env.pass_v2, details=env.details,
                profile=env.profile, margin=env.scorer.margin, response=_component_id(env.response),
                sampler=_sampler_id(env.sampler))


def _arrays(obj, names):
    return {name: getattr(obj, name) for name in names}


def capture(env):
    scorer = env.scorer
    save_sampler = getattr(env.sampler, "snapshot", None)
    return _copy(dict(version=_VERSION, setup=_setup(env), slots=_arrays(env, _SLOT_ARRAYS),
                      response_state=env.response_state, follower=_arrays(env.follower, _FOLLOWER_ARRAYS),
                      contacts=_arrays(scorer.contacts, _CONTACT_ARRAYS),
                      tracks=_arrays(scorer.contacts.tracks, _TRACK_ARRAYS), slow_tick=scorer.slow_tick,
                      seen_history=scorer.seen_history,
                      recorded_approaches=scorer.recorded_approaches, last_events=scorer.last_events,
                      last_gap_m=scorer.last_gap_m, release_events=env.release_events, timings=env.timings,
                      rng=env.rng.bit_generator.state, sampler_state=save_sampler() if save_sampler else None))


def _array(value, name, shape, dtype=None):
    if (not isinstance(value, np.ndarray) or value.shape != shape
            or (dtype is not None and value.dtype != dtype)):
        raise ValueError(f"invalid replay snapshot {name}, expected shape {shape} and dtype {dtype}")
    return value


def _check_arrays(values, obj, names, width=None):
    if set(values) != set(names):
        raise ValueError(f"invalid replay snapshot fields, expected {names}")
    for name in names:
        template = getattr(obj, name)
        shape = template.shape
        if width is not None and len(shape) >= 2:
            shape = (shape[0], width, *shape[2:])
        _array(values[name], name, shape, template.dtype)


def restore(env, state):
    if isinstance(state, dict) and ((state.get("version") == 1 and state.keys() == _STATE_FIELDS - {"seen_history"})
                                    or (state.get("version") == 2 and state.keys() == _STATE_FIELDS)):
        # Neither older format establishes that the car had room to stop when warned.
        state = dict(state, version=_VERSION, seen_history=np.zeros_like(env.scorer.seen_history))
    if not isinstance(state, dict) or state.get("version") != _VERSION:
        raise ValueError("unsupported replay snapshot version")
    if state.keys() != _STATE_FIELDS:
        raise ValueError("invalid replay snapshot fields")
    setup = _setup(env)
    if not isinstance(state["setup"], dict) or state["setup"].keys() != setup.keys():
        raise ValueError("invalid replay snapshot settings")
    for name in setup:
        if state["setup"][name] != setup[name]:
            raise ValueError(f"replay snapshot {name} differs from this environment")

    # Prepare a detached state, validate compatible layouts, and gather the
    # recorded endpoints before changing any live slot or controller memory.
    state = _copy(state)
    slots, contacts, tracks = state["slots"], state["contacts"], state["tracks"]
    _check_arrays(slots, env, _SLOT_ARRAYS)
    _check_arrays(state["follower"], env.follower, _FOLLOWER_ARRAYS)
    if not isinstance(contacts["keys"], np.ndarray) or contacts["keys"].ndim != 2:
        raise ValueError("invalid replay snapshot contact keys")
    width = contacts["keys"].shape[1]
    _check_arrays(contacts, env.scorer.contacts, _CONTACT_ARRAYS, width)
    _check_arrays(tracks, env.scorer.contacts.tracks, _TRACK_ARRAYS, width)
    if width < 2 or np.any((contacts["count"] < 0) | (contacts["count"] > width)):
        raise ValueError("invalid replay snapshot contact counts")
    slow = env.scorer.slow_tick
    _array(state["slow_tick"], "slow_tick", slow.shape, slow.dtype)
    _array(state["seen_history"], "seen_history", slow.shape, np.uint64)
    if state["last_gap_m"] is not None:
        _array(state["last_gap_m"], "last_gap_m", (env.batch_size,), np.dtype(float))
    ids, ticks, starts = (slots[name] for name in ("scenario_ids", "ticks", "start_ticks"))
    warm, elapsed = slots["warmup_remaining"], slots["elapsed_ticks"]
    live = ids >= 0
    if (np.any(ids < -1) or np.any(ticks[~live] != -1) or np.any(starts[~live] != -1)
            or np.any(warm[~live] != 0) or np.any(elapsed[~live] != 0)):
        raise ValueError("invalid replay snapshot uninitialized slot")
    if (np.any((warm < 0) | (warm > env.warmup_ticks)) or np.any((elapsed < 0) | (elapsed >= env.episode_ticks))
            or np.any((warm > 0) & (elapsed > 0)) or np.any(ticks[live] != (starts + elapsed - warm)[live])):
        raise ValueError("invalid replay snapshot episode counters")
    frame = None
    if live.any():
        env.starts.validate(np.column_stack((ids[live], starts[live])), int(live.sum()))
        initial = env._initial_response(env.batch_size)
        actuator = _array(state["response_state"], "response_state", initial.shape)
        if actuator.dtype.kind not in "biufc" or not np.isfinite(actuator).all():
            raise ValueError("invalid replay snapshot response state")
        frame = env.bank.gather(np.where(live, ids, 0), np.where(live, ticks, 0))
    elif state["response_state"] is not None:
        raise ValueError("invalid replay snapshot response state for uninitialized slots")

    rng = np.random.default_rng()
    rng.bit_generator.state = state["rng"]
    timings = state["timings"]
    if timings.keys() != env.timings.keys() or not all(np.isfinite(v) and v >= 0 for v in timings.values()):
        raise ValueError("invalid replay snapshot timings")
    for name in ("recorded_approaches", "last_events", "release_events"):
        if not isinstance(state[name], dict):
            raise ValueError(f"invalid replay snapshot {name}")
    restore_sampler = getattr(env.sampler, "restore", None)
    if restore_sampler is not None:
        restore_sampler(state["sampler_state"])
    elif state["sampler_state"] is not None:
        raise ValueError("unexpected replay snapshot sampler state")
    for target, values in ((env, slots), (env.follower, state["follower"]), (env.scorer.contacts, contacts),
                           (env.scorer.contacts.tracks, tracks)):
        for name, value in values.items():
            setattr(target, name, value)
    for name in ("slow_tick", "seen_history", "last_events", "last_gap_m", "recorded_approaches"):
        setattr(env.scorer, name, state[name])
    env.response_state = state["response_state"]
    env.release_events = state["release_events"]
    env.rng.bit_generator.state = rng.bit_generator.state
    env.timings = timings
    env._frame = frame
