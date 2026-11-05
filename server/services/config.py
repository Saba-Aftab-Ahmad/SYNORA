"""
server/services/config.py
=========================
Validation of the few settings a person may choose when joining a training:
the number of rounds and the data partitioning.  Everything else (learning
rate, epochs, batch size, timeout, threshold, client selection) is fixed by
the server in server/training_settings.py; such keys sent by a client are
ignored.
"""

from typing import Optional, Tuple

from server import training_settings
from server.api_errors import bad_request

DEFAULT_CONFIG = training_settings.DEFAULT_CONFIG
# the only settings the person who starts a training may choose
USER_SETTINGS = tuple(training_settings.USER_DEFAULTS)
PARTITION_TYPES = ("language", "iid", "dirichlet")


def _int(cfg: dict, key: str, lo: int, hi: int, default: int) -> int:
    value = cfg.get(key, default)
    try:
        if isinstance(value, bool):
            raise ValueError
        value = int(value)
    except (TypeError, ValueError):
        raise bad_request(f"'{key}' must be an integer", key)
    if not lo <= value <= hi:
        raise bad_request(f"'{key}' must be between {lo} and {hi}", key)
    return value


def _float(cfg: dict, key: str, lo: float, hi: float, default: float) -> float:
    value = cfg.get(key, default)
    try:
        if isinstance(value, bool):
            raise ValueError
        value = float(value)
    except (TypeError, ValueError):
        raise bad_request(f"'{key}' must be a number", key)
    if not (lo <= value <= hi):
        raise bad_request(f"'{key}' must be between {lo} and {hi}", key)
    return value


def wanted_rounds(raw: Optional[dict]) -> int:
    """The number of rounds one client asked for (its own choice, 1-100)."""
    raw = dict(raw or {})
    value = raw.get("total_rounds", raw.get("num_rounds", raw.get("totalRounds")))
    default = DEFAULT_CONFIG["total_rounds"]
    return _int({"total_rounds": value if value is not None else default}, "total_rounds", 1, 100, 20)


def normalize_config(raw: Optional[dict]) -> dict:
    """Validate the user-chosen settings and return the complete session config (fixed server settings included)."""
    raw = dict(raw or {})
    cfg = dict(DEFAULT_CONFIG)
    # accept the camelCase / alias names used by the first frontend
    aliases = {
        "num_rounds": "total_rounds",
        "totalRounds": "total_rounds",
        "partitionType": "partition_type",
        "alpha": "dirichlet_alpha",
    }
    for old, new in aliases.items():
        if old in raw and new not in raw:
            raw[new] = raw[old]
    if raw.get("partition_type") == "non_iid":
        raw["partition_type"] = "dirichlet"
    if raw.get("aggregation_method") not in (None, "fedavg"):
        raise bad_request(
            "only 'fedavg' is available (FedProx is future work in the SRS/SDS)", "aggregation_method"
        )
    cfg.update({k: raw[k] for k in USER_SETTINGS if raw.get(k) is not None})

    cfg["total_rounds"] = _int(cfg, "total_rounds", 1, 100, 20)
    cfg["dirichlet_alpha"] = _float(cfg, "dirichlet_alpha", 0.05, 10.0, 0.5)
    if cfg["partition_type"] not in PARTITION_TYPES:
        raise bad_request("'partition_type' must be language, iid or dirichlet", "partition_type")
    return cfg


def own_partition(raw: Optional[dict], cfg: dict) -> Tuple[str, float]:
    """The partitioning a joining client asked for (falls back to the session's when it sent none)."""
    raw = dict(raw or {})
    chosen = {
        key: raw.get(key, raw.get(alias))
        for key, alias in (("partition_type", "partitionType"), ("dirichlet_alpha", "alpha"))
    }
    chosen = {key: value for key, value in chosen.items() if value is not None}
    defaults = {"partition_type": cfg["partition_type"], "dirichlet_alpha": cfg["dirichlet_alpha"]}
    normalized = normalize_config({**defaults, **chosen})
    return normalized["partition_type"], normalized["dirichlet_alpha"]
