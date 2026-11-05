"""
server/services/clients.py
==========================
Browser clients: join (US-08, US-06 capability reporting), pause / resume and
leave.
"""

import secrets
import threading
import uuid
from typing import Optional

from sqlalchemy import text

from server import data_service, model_spec, training_settings
from server.api_errors import bad_request, conflict
from server.database import db
from server.models import Client, utcnow
from server.services.common import (
    close_session,
    event,
    get_session,
    live_clients,
    safe_float,
    safe_int,
)
from server.services.config import normalize_config, own_partition, wanted_rounds
from server.services.sessions import (
    activate_if_pending,
    create_session,
    list_joinable_sessions,
)

_join_lock = threading.Lock()
BACKENDS = ("webgpu", "webgl", "wasm", "cpu")


def capability_score(cpu_cores, memory_gb, backend) -> float:
    """0..1 resource score used by resource-aware selection (SDS 3.1.2.2)."""
    cores = min(max(int(cpu_cores or 1), 1), 16) / 16.0
    mem = min(max(float(memory_gb or 1), 0.25), 16.0) / 16.0
    be = {"webgpu": 1.0, "webgl": 0.6, "wasm": 0.35, "cpu": 0.2}.get((backend or "cpu"), 0.2)
    return round(0.4 * cores + 0.3 * mem + 0.3 * be, 4)


def join_session(config_in: Optional[dict], info: dict, mode: str = "auto", session_id: Optional[str] = None) -> dict:
    """
    Register a browser client and attach it to the training.

    mode="auto" (default - what "Start Training" uses): join the running
                training, or start one from `config_in` when none is running.
                No other client has to be present and nothing is waited for.
    mode="join": join the running session `session_id`.
    mode="new" : always start a new session from `config_in` (API / tests only).

    Rounds and data partitioning are taken from `config_in` for THIS client
    only; a client that sends none inherits the session's partitioning.
    Returns {"session", "client", "created_session"}.
    """
    if mode not in ("auto", "join", "new"):
        raise bad_request("mode must be 'auto', 'join' or 'new'", "mode")
    if mode == "join" and not session_id:
        raise bad_request("session_id is required when mode is 'join'", "session_id")

    with _join_lock:
        if db.engine.dialect.name == "postgresql":
            db.session.execute(text("SELECT pg_advisory_xact_lock(727275)"))

        rounds_wanted = wanted_rounds(config_in)       # validated before anything is created
        sess = None
        created = False
        if mode != "new":
            joinable = list_joinable_sessions()
            if mode == "join":
                sess = next((x for x in joinable if x.session_id == session_id), None)
                if sess is None:
                    db.session.commit()
                    raise conflict(
                        "That session is no longer running. Please choose again.", "session_unavailable"
                    )
            elif joinable:
                sess = joinable[0]
        if sess is None:
            sess = create_session(normalize_config(config_in))
            created = True
        cfg = sess.config()

        live = live_clients(sess.session_id)
        if len(live) >= training_settings.MAX_LIVE_CLIENTS:
            db.session.rollback()
            raise conflict(
                f"This training already has {len(live)} devices connected (the limit is "
                f"{training_settings.MAX_LIVE_CLIENTS}). Please try again in a moment.",
                "session_full",
            )

        partition_type, alpha = own_partition(config_in, cfg)
        idx = _free_partition_index(live, partition_type, (info.get("preferred_language") or "").strip())
        language = model_spec.LABELS[idx % model_spec.NUM_CLASSES] if partition_type == "language" else None
        partition_name = (
            data_service.LANGUAGE_TO_PARTITION.get(language) if language else f"{partition_type}_{idx}"
        )

        token = secrets.token_urlsafe(24)
        base_name = (str(info.get("client_name") or "").replace(",", " ").strip() or f"Client-{idx + 1}")[:80]
        name = base_name
        if Client.query.filter_by(client_name=name).first():
            name = f"{base_name}-{token[:4]}"

        backend = info.get("backend") if info.get("backend") in BACKENDS else "cpu"
        cores = safe_int(info.get("cpu_cores"), 1, 256)
        mem = safe_float(info.get("memory_gb"), 0.1, 1024)
        client = Client(
            client_id=str(uuid.uuid4()),
            client_name=name,
            partition=partition_name,
            status="active",
            session_id=sess.session_id,
            partition_index=idx,
            language=language,
            session_token=token,
            cpu_cores=cores,
            memory_gb=mem,
            backend=backend,
            webgpu_available=bool(info.get("webgpu_available")),
            webnn_available=bool(info.get("webnn_available")),
            capability_score=capability_score(cores, mem, backend),
            user_agent=str(info.get("user_agent") or "")[:200],
            last_seen=utcnow(),
            ready=False,
            rounds_wanted=rounds_wanted,
            partition_type=partition_type,
            dirichlet_alpha=alpha,
            joined_round=0 if created else int(sess.current_round or 0),
        )
        db.session.add(client)
        event(sess.session_id, client.client_id, "client_joined", f"{name} idx={idx} backend={backend} rounds={rounds_wanted}")
        db.session.flush()
        activate_if_pending(sess)       # first client: the training starts right now, nobody is waited for
        db.session.commit()
        return {"session": sess, "client": client, "created_session": created}


def _free_partition_index(live: list, partition_type: str, preferred_language: str) -> int:
    """The data shard follows from the join index: the lowest free index among the live clients."""
    used = {c.partition_index for c in live}
    idx = None
    if partition_type == "language" and preferred_language in model_spec.LABELS:
        first = model_spec.LABELS.index(preferred_language)
        idx = next(
            (i for i in range(first, training_settings.MAX_LIVE_CLIENTS, model_spec.NUM_CLASSES) if i not in used),
            None,
        )
    if idx is None:
        idx = next(i for i in range(training_settings.MAX_LIVE_CLIENTS) if i not in used)
    return idx


def touch(client: Client) -> None:
    """Record a sign of life (rate-limited to one database write every 4 s)."""
    now = utcnow()
    if client.last_seen is None or (now - client.last_seen).total_seconds() > 4:
        client.last_seen = now
        db.session.commit()


def set_client_state(client: Client, state: str) -> None:
    """Pause or resume a client (`state` is 'active' or 'paused')."""
    if state not in ("active", "paused"):
        raise bad_request("state must be 'active' or 'paused'", "state")
    if client.status != state:
        client.status = state
        event(client.session_id, client.client_id, "client_" + ("paused" if state == "paused" else "resumed"))
    client.last_seen = utcnow()
    db.session.commit()


def leave_session(client: Client, reason: str = "left") -> None:
    """Mark the client as gone; abort the session when nobody is left."""
    client.status = "left"
    event(client.session_id, client.client_id, "client_left", reason)
    db.session.commit()
    sess = get_session(client.session_id)
    if sess and sess.status in ("pending", "active") and not live_clients(sess.session_id):
        close_session(sess, "aborted", "all clients left")
        db.session.commit()
