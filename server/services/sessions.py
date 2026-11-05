"""
server/services/sessions.py
===========================
The shared training ("session"): find the running one, create a new one,
activate it and describe it to a client that is about to join.
"""

import json
import uuid
from typing import List, Optional

from server import model_spec, weight_codec
from server.database import db
from server.models import (
    ExperimentLog,
    ExperimentSession,
    ModelCheckpoint,
    iso,
    utcnow,
)
from server.services.common import (
    PENDING_GRACE_SECONDS,
    close_session,
    event,
    latest_log,
    live_clients,
    planned_rounds,
)
from server.services.rounds import open_round


def latest_session() -> Optional[ExperimentSession]:
    """
    The training the dashboards / exports / status bars show when no explicit
    session id is given:
      1. the training that is running right now (newest, with live clients), else
      2. the most recent training that produced results, else
      3. the newest session of any kind.
    Read-only: it never closes anything.
    """
    running = (
        ExperimentSession.query.filter(ExperimentSession.status.in_(("pending", "active")))
        .order_by(ExperimentSession.created_at.desc())
        .all()
    )
    for sess in running:
        fresh = (utcnow() - sess.created_at).total_seconds() < PENDING_GRACE_SECONDS
        if fresh or live_clients(sess.session_id):
            return sess
    row = db.session.query(ExperimentLog.session_id).order_by(ExperimentLog.logged_at.desc()).first()
    if row and row[0]:
        found = db.session.get(ExperimentSession, row[0])
        if found is not None:
            return found
    return ExperimentSession.query.order_by(ExperimentSession.created_at.desc()).first()


def list_joinable_sessions() -> List[ExperimentSession]:
    """
    Every pending/active session a new client may join, newest first.

    Sessions that have no live client left (and are not a freshly created
    pending one) are closed here as a housekeeping step.
    """
    candidates = (
        ExperimentSession.query.filter(ExperimentSession.status.in_(("pending", "active")))
        .order_by(ExperimentSession.created_at.desc())
        .all()
    )
    joinable = []
    for sess in candidates:
        live = live_clients(sess.session_id)
        fresh = (utcnow() - sess.created_at).total_seconds() < PENDING_GRACE_SECONDS
        if live or (sess.status == "pending" and fresh):
            joinable.append(sess)
        else:
            close_session(sess, "aborted", "no live clients")
    return joinable


def joinable_summary() -> List[dict]:
    """Small public description of the running training (training page: 'a training is running - join it')."""
    out = []
    for sess in list_joinable_sessions():
        cfg = sess.config()
        latest = latest_log(sess.session_id)
        out.append(
            {
                "session_id": sess.session_id,
                "status": sess.status,
                "current_round": sess.current_round,
                "rounds_completed": ExperimentLog.query.filter_by(session_id=sess.session_id).count(),
                "total_rounds": planned_rounds(sess),
                "partition_type": cfg["partition_type"],
                "dirichlet_alpha": cfg["dirichlet_alpha"],
                "live_clients": len(live_clients(sess.session_id)),
                "accuracy": latest.accuracy if latest else None,
                "f1": latest.f1_macro if latest else None,
                "created_at": iso(sess.created_at),
            }
        )
    db.session.commit()
    return out


def create_session(cfg: dict) -> ExperimentSession:
    """Create a pending session with the server-initialised round-0 model (SDS 3.2.1 step 5)."""
    sess = ExperimentSession(
        session_id=str(uuid.uuid4()),
        status="pending",
        config_json=json.dumps(cfg),
        current_round=0,
        model_version=0,
    )
    db.session.add(sess)
    db.session.add(
        ModelCheckpoint(
            session_id=sess.session_id,
            round_number=0,
            weights_blob=weight_codec.pack_blob(model_spec.init_weights(cfg["seed"])),
        )
    )
    event(sess.session_id, None, "session_created", json.dumps(cfg)[:290])
    return sess


def activate_if_pending(sess: ExperimentSession) -> None:
    """pending -> active and open round 1 (atomic claim, so it happens exactly once)."""
    if sess.status != "pending":
        return
    claimed = ExperimentSession.query.filter_by(session_id=sess.session_id, status="pending").update(
        {"status": "active", "started_at": utcnow()}, synchronize_session=False
    )
    if claimed != 1:
        return
    db.session.refresh(sess)
    open_round(sess, 1)


def start_pending_session(sess: ExperimentSession) -> None:
    """Safety net for a session still 'pending' (normally joining already started it)."""
    if sess.status != "pending":
        return
    if not any(c.status == "active" for c in live_clients(sess.session_id)):
        return
    activate_if_pending(sess)
    db.session.commit()
