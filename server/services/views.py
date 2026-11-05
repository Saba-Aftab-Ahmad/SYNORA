"""
server/services/views.py
========================
What a browser client reads while it trains: the state of the current round
(its poll), its own data shard and the global model.
"""

import base64
from typing import Optional

import numpy as np

from server import data_service, model_spec, weight_codec
from server.api_errors import not_found
from server.database import db
from server.models import (
    Client,
    ClientUpdate,
    ExperimentLog,
    ModelCheckpoint,
    iso,
    utcnow,
)
from server.services.clients import touch
from server.services.common import (
    client_partition,
    get_session,
    latest_log,
    latest_round,
    live_clients,
    planned_rounds,
    rounds_done_map,
    wanted,
)
from server.services.rounds import process_round
from server.services.sessions import start_pending_session


def current_round_view(client: Client) -> dict:
    """
    The poll of one client (also drives the round state machine).

    `phase` tells the browser what to do: train, wait, not_selected,
    my_rounds_done, session_complete or aborted.
    """
    sess = get_session(client.session_id)
    if sess is None:
        raise not_found("Session no longer exists", "session_not_found")
    touch(client)
    if not client.ready:                 # the browser has loaded the model + data and started polling
        client.ready = True
        db.session.commit()
    start_pending_session(sess)
    db.session.refresh(sess)
    rnd = latest_round(sess.session_id, sess.current_round) if sess.current_round else None
    if rnd is not None and sess.status == "active":
        process_round(sess, rnd)
        db.session.refresh(sess)
        rnd = latest_round(sess.session_id, sess.current_round) if sess.current_round else None

    cfg = sess.config()
    live = live_clients(sess.session_id)
    last = latest_log(sess.session_id)
    mine_done = rounds_done_map(sess.session_id).get(client.client_id, 0)
    view = {
        "session_id": sess.session_id,
        "session_status": sess.status,
        "total_rounds": planned_rounds(sess),
        "my_rounds_wanted": wanted(client, cfg),
        "my_rounds_done": mine_done,
        "round_number": sess.current_round,
        "round_state": rnd.state if rnd else "waiting",
        "rounds_completed": ExperimentLog.query.filter_by(session_id=sess.session_id).count(),
        "model_version": sess.model_version,
        "required_model_version": max(sess.current_round - 1, 0),
        "live_clients": len(live),
        "clients_total": Client.query.filter_by(session_id=sess.session_id).count(),
        "deadline": iso(rnd.deadline) if rnd else None,
        "server_time": iso(utcnow()),
        "client_status": client.status,
        "selected": False,
        "submitted": False,
        "received": 0,
        "phase": "waiting",
        "last_round": last.to_dict() if last else None,
    }
    if sess.status == "completed":
        view["phase"] = "session_complete"
    elif sess.status == "aborted":
        view["phase"] = "aborted"
    elif mine_done >= wanted(client, cfg):
        view["phase"] = "my_rounds_done"        # this client got all the rounds it asked for; others carry on
    elif rnd is not None:
        submitted_ids = {
            u.client_id
            for u in ClientUpdate.query.filter_by(session_id=sess.session_id, round_number=rnd.round_number).all()
        }
        view["received"] = len(submitted_ids)
        view["selected"] = client.client_id in rnd.selected_list()
        view["submitted"] = client.client_id in submitted_ids
        view["selected_count"] = len(rnd.selected_list())
        if rnd.state in ("open", "collecting") and view["selected"] and not view["submitted"] and client.status == "active":
            view["phase"] = "train"
        elif view["submitted"] or (view["selected"] and rnd.state == "aggregating"):
            view["phase"] = "wait"
        else:
            view["phase"] = "not_selected"      # joined while this round was running -> starts with the next one
    return view


def client_shard_payload(client: Client) -> dict:
    """The client's own training data (token ids + labels) - 2000 samples at most."""
    sess = get_session(client.session_id)
    cfg = sess.config()
    partition_type, alpha = client_partition(client, cfg)
    x, y = data_service.client_shard(partition_type, client.partition_index or 0, client.language or "", alpha, cfg["seed"])
    return {
        "num_samples": int(len(y)),
        "seq_len": int(x.shape[1]),
        "x_b64": base64.b64encode(np.ascontiguousarray(x, dtype="<u2").tobytes()).decode("ascii"),
        "labels": [int(v) for v in y],
        "label_distribution": data_service.shard_label_distribution(y),
        "language": client.language,
        "partition_type": partition_type,
        "partition_index": client.partition_index,
    }


def global_model_payload(session_id: str, since: Optional[int] = None) -> dict:
    """The newest global model; `weights` is None when the caller already has version `since`."""
    sess = get_session(session_id)
    if sess is None:
        raise not_found("Session not found", "session_not_found")
    ck = (
        ModelCheckpoint.query.filter(ModelCheckpoint.session_id == session_id, ModelCheckpoint.weights_blob.isnot(None))
        .order_by(ModelCheckpoint.round_number.desc())
        .first()
    )
    if ck is None:
        raise not_found("No checkpoint stored for this session", "checkpoint_not_found")
    base = {
        "session_id": session_id,
        "version": ck.round_number,
        "round": ck.round_number,
        "architecture": model_spec.architecture(),
        "accuracy": ck.accuracy,
        "loss": ck.loss,
    }
    if since is not None and int(since) == ck.round_number:
        base["up_to_date"] = True
        base["weights"] = None
        return base
    base["up_to_date"] = False
    base["weights"] = weight_codec.encode_weights(weight_codec.unpack_blob(ck.weights_blob))
    return base
