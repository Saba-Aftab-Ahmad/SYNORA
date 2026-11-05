"""
server/services/common.py
=========================
Constants and small database helpers shared by every service module:
liveness rules, the event log, "how many rounds did a client do / want" and
the planned end of a training.
"""

from datetime import timedelta
from typing import Dict, List, Optional, Tuple

from server.database import db
from server.models import (
    Client,
    ClientEvent,
    ClientUpdate,
    ExperimentLog,
    ExperimentSession,
    Round,
    utcnow,
)

# A client that has not contacted the server for this long is considered gone.
LIVE_SECONDS = 75
# A session that nobody has joined for this long (while pending) is abandoned.
PENDING_GRACE_SECONDS = 60


def event(session_id: Optional[str], client_id: Optional[str], event_type: str, detail: str = "") -> None:
    """Append one row to the client/session event log (committed with the caller's transaction)."""
    db.session.add(
        ClientEvent(session_id=session_id, client_id=client_id, event_type=event_type, detail=(detail or "")[:300])
    )


def safe_int(value, lo: int, hi: int) -> Optional[int]:
    """`value` as an int inside [lo, hi], else None (client-supplied numbers are never trusted)."""
    try:
        value = int(value)
        return value if lo <= value <= hi else None
    except (TypeError, ValueError):
        return None


def safe_float(value, lo: float, hi: float) -> Optional[float]:
    """`value` as a float inside [lo, hi], else None."""
    try:
        value = float(value)
        return value if lo <= value <= hi else None
    except (TypeError, ValueError):
        return None


# ── lookups ──────────────────────────────────────────────────────────────

def get_session(session_id: str) -> Optional[ExperimentSession]:
    return db.session.get(ExperimentSession, session_id)


def latest_round(session_id: str, round_number: int) -> Optional[Round]:
    """The newest attempt of one round (a failed round is re-opened as a new row)."""
    return (
        Round.query.filter_by(session_id=session_id, round_number=round_number).order_by(Round.id.desc()).first()
    )


def latest_log(session_id: str) -> Optional[ExperimentLog]:
    """Result row of the most recently aggregated round."""
    return (
        ExperimentLog.query.filter_by(session_id=session_id).order_by(ExperimentLog.round_number.desc()).first()
    )


def live_clients(session_id: str, include_paused: bool = True) -> List[Client]:
    """Clients of the session that are connected and not gone (seen within LIVE_SECONDS)."""
    cutoff = utcnow() - timedelta(seconds=LIVE_SECONDS)
    statuses = ("active", "paused") if include_paused else ("active",)
    return (
        Client.query.filter(Client.session_id == session_id, Client.status.in_(statuses), Client.last_seen >= cutoff)
        .order_by(Client.partition_index)
        .all()
    )


def close_session(sess: ExperimentSession, status: str, reason: str) -> None:
    """Mark the session `completed` or `aborted` and log why."""
    sess.status = status
    sess.ended_at = utcnow()
    event(sess.session_id, None, f"session_{status}", reason)


# ── per-client rounds / partitioning ─────────────────────────────────────

def rounds_done_map(session_id: str) -> Dict[str, int]:
    """client_id -> number of rounds that client has contributed an update to."""
    rows = (
        db.session.query(ClientUpdate.client_id, db.func.count(ClientUpdate.id))
        .filter(ClientUpdate.session_id == session_id)
        .group_by(ClientUpdate.client_id)
        .all()
    )
    return {cid: int(n) for cid, n in rows}


def wanted(client: Client, cfg: dict) -> int:
    """How many rounds this client asked for (its own choice)."""
    return int(client.rounds_wanted or cfg["total_rounds"])


def client_partition(client: Client, cfg: dict) -> Tuple[str, float]:
    """(partition_type, dirichlet_alpha) of ONE client - its own choice, else the session's."""
    alpha = client.dirichlet_alpha if client.dirichlet_alpha is not None else cfg["dirichlet_alpha"]
    return client.partition_type or cfg["partition_type"], float(alpha)


def planned_rounds(
    sess: ExperimentSession,
    clients: Optional[List[Client]] = None,
    done: Optional[Dict[str, int]] = None,
) -> int:
    """Where the training is expected to end: the furthest round any (still interested) client plans to reach."""
    if sess.status == "completed":
        return max(sess.current_round, 1)
    cfg = sess.config()
    clients = clients if clients is not None else Client.query.filter_by(session_id=sess.session_id).all()
    done = done if done is not None else rounds_done_map(sess.session_id)
    ends = [
        (c.joined_round or 0) + wanted(c, cfg)
        for c in clients
        if c.status != "left" or done.get(c.client_id, 0) >= wanted(c, cfg)
    ]
    return max([sess.current_round, *ends]) if ends else max(sess.current_round, cfg["total_rounds"])
