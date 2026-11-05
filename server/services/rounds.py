"""
server/services/rounds.py
=========================
The round state machine: automatic client selection, opening a round, timeouts
and re-opening, FedAvg aggregation, server-side evaluation and the decision
whether the training goes on or is complete.

    open -> collecting -> aggregating -> complete      (+ failed -> re-opened)

Everything is driven lazily by the clients' polling / submitting calls
(`process_round`), so no background worker is needed.
"""

import json
import random
import time
from datetime import timedelta
from typing import Dict, List, Optional

import numpy as np

from server import data_service, model_eval, training_settings, weight_codec
from server.database import db
from server.fedavg import fedavg_aggregate
from server.models import (
    Client,
    ClientSelectionLog,
    ClientUpdate,
    ExperimentLog,
    ExperimentSession,
    ModelCheckpoint,
    Round,
    utcnow,
)
from server.services.common import (
    LIVE_SECONDS,
    close_session,
    event,
    live_clients,
    rounds_done_map,
    wanted,
)

# A round stuck in "aggregating" (worker crashed) is re-claimed after this.
AGGREGATING_STALE_SECONDS = 60
MAX_ROUND_ATTEMPTS = 3
KEEP_CHECKPOINTS_WITH_WEIGHTS = 3


# ── client selection and opening a round ─────────────────────────────────

def select_clients(sess: ExperimentSession, cfg: dict, round_number: int, attempt: int) -> List[Client]:
    """
    AUTOMATIC client selection (SRS US-12 / US-13) - nobody chooses it:

      * every ready, active client takes part (the normal case), or
      * when more clients are online than `max_clients_per_round`, the server
        picks them: most places by capability score (resource-aware, US-13), a
        few by random draw (random baseline, US-12) so weak devices still get
        a turn.
    A client that has not finished loading yet ("not ready"), a paused client
    and a client that already got all the rounds it asked for are never put
    into a round; a newcomer therefore never makes the others wait.
    The decision for every online client is written to the selection log.
    """
    live = live_clients(sess.session_id)
    done = rounds_done_map(sess.session_id)
    finished = {c.client_id for c in live if done.get(c.client_id, 0) >= wanted(c, cfg)}
    active = [c for c in live if c.status == "active" and c.client_id not in finished]
    ready = [c for c in active if c.ready]
    eligible = ready or active          # nobody is ready yet (first client still loading) -> everybody active
    cap = int(cfg.get("max_clients_per_round") or training_settings.MAX_CLIENTS_PER_ROUND)
    rng = random.Random(f"{cfg['seed']}-{round_number}-{attempt}")

    reasons: Dict[str, str] = {}
    if len(eligible) <= cap:
        strategy = "auto_all"
        chosen = list(eligible)
        for c in chosen:
            reasons[c.client_id] = "all available clients take part"
    else:
        strategy = "auto_resource"
        n_fair = max(1, int(round(cap * training_settings.FAIRNESS_FRACTION)))
        shuffled = sorted(eligible, key=lambda c: c.client_id)
        rng.shuffle(shuffled)
        ranked = sorted(shuffled, key=lambda c: -(c.capability_score or 0))
        top, rest = ranked[: cap - n_fair], ranked[cap - n_fair:]
        fair = rng.sample(rest, min(n_fair, len(rest)))
        chosen = top + fair
        for c in top:
            reasons[c.client_id] = "highest capability score"
        for c in fair:
            reasons[c.client_id] = "random draw (fairness place)"

    chosen_ids = {c.client_id for c in chosen}
    for c in live:
        if c.client_id in chosen_ids:
            reason = reasons[c.client_id]
        elif c.client_id in finished:
            reason = "client finished its own rounds"
        elif c.status == "paused":
            reason = "client paused"
        elif not c.ready and ready:
            reason = "still loading - takes part from the next round"
        else:
            reason = "not drawn (per-round limit)"
        db.session.add(
            ClientSelectionLog(
                session_id=sess.session_id,
                round_number=round_number,
                client_id=c.client_id,
                client_name=c.client_name,
                strategy=strategy,
                selected=c.client_id in chosen_ids,
                capability_score=c.capability_score,
                reason=reason,
            )
        )
    return chosen


def anyone_wants_more_rounds(sess: ExperimentSession) -> bool:
    """True while at least one online client (active or paused) has not had all the rounds it asked for."""
    cfg = sess.config()
    done = rounds_done_map(sess.session_id)
    return any(done.get(c.client_id, 0) < wanted(c, cfg) for c in live_clients(sess.session_id))


def open_round(sess: ExperimentSession, round_number: int, attempt: int = 1) -> Optional[Round]:
    """
    Open round `round_number` with the automatically selected clients.

    Returns None (and closes the session) when nobody is left to train.  The
    round is opened EMPTY when everybody online is paused: it picks up the
    first client that resumes or joins (see `process_round`).
    """
    cfg = sess.config()
    chosen = select_clients(sess, cfg, round_number, attempt)
    if not chosen and not anyone_wants_more_rounds(sess):
        if live_clients(sess.session_id):
            close_session(sess, "completed", f"every client finished its rounds ({round_number - 1} rounds)")
        else:
            close_session(sess, "aborted", f"no active clients available for round {round_number}")
        return None
    now = utcnow()
    rnd = Round(
        session_id=sess.session_id,
        round_number=round_number,
        state="open",
        min_clients=max(1, min(cfg["min_participation_threshold"], len(chosen))),
        start_time=now,
        deadline=now + timedelta(seconds=cfg["round_timeout_seconds"]),
        selected_clients=",".join(c.client_id for c in chosen),
        attempt=attempt,
    )
    sess.current_round = round_number
    db.session.add(rnd)
    event(
        sess.session_id, None, "round_opened",
        f"round {round_number} attempt {attempt} selected={len(chosen)}" + ("" if chosen else " (everybody paused - waiting)"),
    )
    return rnd


# ── driving a round ──────────────────────────────────────────────────────

def _pending_live(rnd: Round, submitted: set) -> List[Client]:
    """Selected clients that are still online and have not submitted yet."""
    cutoff = utcnow() - timedelta(seconds=LIVE_SECONDS)
    pending = [c for c in rnd.selected_list() if c not in submitted]
    if not pending:
        return []
    return Client.query.filter(
        Client.client_id.in_(pending), Client.status.in_(("active", "paused")), Client.last_seen >= cutoff
    ).all()


def process_round(sess: ExperimentSession, rnd: Optional[Round]) -> None:
    """
    Drive the round state machine.  Called from every poll / submit, so
    timeouts and exclusion of silent clients need no background worker.

    Rule: the round waits ONLY for clients that are actively training on it.
    Paused, gone or not-yet-ready clients never hold it up, and a lone client
    is aggregated the moment it has submitted.
    """
    if sess.status != "active" or rnd is None:
        return
    if rnd.state == "aggregating":
        since = rnd.aggregating_since or rnd.start_time
        if (utcnow() - since).total_seconds() > AGGREGATING_STALE_SECONDS:
            Round.query.filter_by(id=rnd.id, state="aggregating").update(
                {"state": "collecting", "aggregating_since": None}, synchronize_session=False
            )
            event(sess.session_id, None, "aggregation_recovered", f"round {rnd.round_number}")
            db.session.commit()
            db.session.refresh(rnd)
        else:
            return
    if rnd.state not in ("open", "collecting"):
        return

    cfg = sess.config()
    now = utcnow()
    updates = ClientUpdate.query.filter_by(session_id=sess.session_id, round_number=rnd.round_number).all()
    submitted = {u.client_id for u in updates}
    pending = _pending_live(rnd, submitted)
    active_pending = [c for c in pending if c.status == "active"]
    paused_pending = [c for c in pending if c.status == "paused"]
    timed_out = now >= rnd.deadline
    required = rnd.min_clients or 1

    # Nobody is working on this round and nothing has arrived: hand the round to every
    # online, active client (e.g. the only client was paused and has resumed, or a
    # newcomer arrived).  Nobody has to wait for them, so this is always safe.
    if not active_pending and not submitted:
        chosen = set(rnd.selected_list())
        newcomers = [c.client_id for c in live_clients(sess.session_id) if c.status == "active" and c.client_id not in chosen]
        if newcomers:
            Round.query.filter_by(id=rnd.id).update(
                {
                    "selected_clients": ",".join(rnd.selected_list() + newcomers),
                    "deadline": now + timedelta(seconds=cfg["round_timeout_seconds"]),
                },
                synchronize_session=False,
            )
            event(sess.session_id, None, "round_joined", f"round {rnd.round_number}: +{len(newcomers)} client(s)")
            db.session.commit()
            db.session.refresh(rnd)
            return

    if active_pending and not timed_out:
        return                                   # somebody is still training -> wait for them, and only them
    if len(submitted) >= required:
        _aggregate(sess, rnd, updates, dropped=[c for c in rnd.selected_list() if c not in submitted])
        return

    # Nothing to aggregate.  If everybody selected is merely paused (or the round was opened empty)
    # keep the session alive instead of failing the round.
    if (paused_pending or not rnd.selected_list()) and live_clients(sess.session_id):
        if (rnd.deadline - now).total_seconds() < cfg["round_timeout_seconds"] / 2:
            Round.query.filter_by(id=rnd.id).update(
                {"deadline": now + timedelta(seconds=cfg["round_timeout_seconds"])}, synchronize_session=False
            )
            db.session.commit()
            db.session.refresh(rnd)
        return
    _fail_round(sess, rnd, len(submitted), required, timed_out)


def _fail_round(sess: ExperimentSession, rnd: Round, received: int, required: int, timed_out: bool) -> None:
    """Participation threshold not met (SDS: re-open the round, abort after N attempts)."""
    why = "round timeout" if timed_out else "selected clients left"
    ok = Round.query.filter(Round.id == rnd.id, Round.state.in_(("open", "collecting"))).update(
        {"state": "failed", "end_time": utcnow()}, synchronize_session=False
    )
    if ok != 1:
        db.session.commit()
        return
    ClientUpdate.query.filter_by(session_id=sess.session_id, round_number=rnd.round_number).delete()
    event(sess.session_id, None, "round_failed", f"round {rnd.round_number}: {received}/{required} updates ({why})")
    attempt = (rnd.attempt or 1) + 1
    if attempt > MAX_ROUND_ATTEMPTS:
        close_session(sess, "aborted", f"round {rnd.round_number} failed {MAX_ROUND_ATTEMPTS} times")
    else:
        open_round(sess, rnd.round_number, attempt)
    db.session.commit()


# ── aggregation ──────────────────────────────────────────────────────────

def _aggregate(sess: ExperimentSession, rnd: Round, updates: List[ClientUpdate], dropped: List[str]) -> None:
    """FedAvg the submitted updates, evaluate the result on the server's validation set and log it."""
    claimed = Round.query.filter(Round.id == rnd.id, Round.state.in_(("open", "collecting"))).update(
        {"state": "aggregating", "aggregating_since": utcnow()}, synchronize_session=False
    )
    db.session.commit()
    if claimed != 1:
        return  # another request is already aggregating this round

    cfg = sess.config()
    t0 = time.perf_counter()
    try:
        weights = {u.client_id: weight_codec.unpack_blob(u.weights_blob) for u in updates}
        sizes = {u.client_id: int(u.dataset_size) for u in updates}
        agg = fedavg_aggregate(weights, sizes)
        agg = [np.asarray(a, dtype=np.float32) for a in agg]
        if not all(np.all(np.isfinite(a)) for a in agg):
            raise ValueError("aggregated weights contain NaN/Inf")
        agg_ms = (time.perf_counter() - t0) * 1000.0
        val_x, val_y = data_service.validation_set()
        ev = model_eval.evaluate(agg, val_x, val_y)
        _evaluate_client_models(updates, weights, val_x, val_y)
    except Exception as exc:  # pragma: no cover - defensive
        Round.query.filter_by(id=rnd.id).update({"state": "failed", "end_time": utcnow()})
        close_session(sess, "aborted", f"aggregation error: {exc}")
        db.session.commit()
        print(f"[AGGREGATE] round {rnd.round_number} FAILED: {exc}")
        return

    now = utcnow()
    n = rnd.round_number
    client_metrics = _client_metrics(updates)
    accs = [u.local_accuracy for u in updates if u.local_accuracy is not None]
    losses = [u.local_loss for u in updates if u.local_loss is not None]
    duration = (now - rnd.start_time).total_seconds()

    db.session.add(
        ModelCheckpoint(
            session_id=sess.session_id,
            round_number=n,
            weights_blob=weight_codec.pack_blob(agg),
            accuracy=ev["accuracy"],
            loss=ev["loss"],
            num_clients=len(updates),
        )
    )
    db.session.add(
        ExperimentLog(
            session_id=sess.session_id,
            round_number=n,
            accuracy=ev["accuracy"],
            loss=ev["loss"],
            precision_macro=ev["precision"],
            recall_macro=ev["recall"],
            f1_macro=ev["f1"],
            avg_local_accuracy=float(np.mean(accs)) if accs else None,
            avg_local_loss=float(np.mean(losses)) if losses else None,
            participating_clients=",".join(m["client_name"] for m in client_metrics),
            client_count=len(updates),
            payload_bytes=int(sum(u.payload_bytes or 0 for u in updates)),
            aggregation_ms=round(agg_ms, 2),
            round_duration_seconds=round(duration, 3),
            aggregation_method=cfg["aggregation_method"],
            per_class_json=json.dumps(ev["per_class"]),
            client_metrics_json=json.dumps(client_metrics),
            logged_at=now,
        )
    )
    Round.query.filter_by(id=rnd.id).update(
        {
            "state": "complete",
            "end_time": now,
            "duration_seconds": duration,
            "global_accuracy": ev["accuracy"],
            "global_loss": ev["loss"],
        }
    )
    for cid in dropped:
        event(sess.session_id, cid, "client_dropped", f"round {n}: no update before aggregation")
    for u in updates:
        u.weights_blob = None  # free space; only the aggregate is kept
    sess.model_version = n
    event(sess.session_id, None, "round_complete", f"round {n} acc={ev['accuracy']:.4f} clients={len(updates)}")

    # keep only the newest checkpoints with weights
    old = ModelCheckpoint.query.filter(
        ModelCheckpoint.session_id == sess.session_id,
        ModelCheckpoint.round_number < n - (KEEP_CHECKPOINTS_WITH_WEIGHTS - 1),
    ).all()
    for ck in old:
        ck.weights_blob = None

    db.session.flush()
    if not anyone_wants_more_rounds(sess):
        close_session(sess, "completed", f"all {n} rounds finished (every client got the rounds it asked for)")
    else:
        open_round(sess, n + 1)
    db.session.commit()
    print(f"[AGGREGATE] session {sess.session_id[:8]} round {n}: acc={ev['accuracy']:.3f} loss={ev['loss']:.3f} clients={len(updates)} ({agg_ms:.0f} ms)")


def _evaluate_client_models(updates: List[ClientUpdate], weights: dict, val_x: np.ndarray, val_y: np.ndarray) -> None:
    """Evaluate every client's OWN model of this round per language (feeds its own Per-Language chart)."""
    for u in updates:
        try:
            own = model_eval.evaluate(weights[u.client_id], val_x, val_y)
            u.val_accuracy = own["accuracy"]
            u.per_class_json = json.dumps(own["per_class"])
        except Exception:  # pragma: no cover - never block the round for a display value
            pass


def _client_metrics(updates: List[ClientUpdate]) -> List[dict]:
    """Per-client numbers stored with the round's result row."""
    names = {c.client_id: c for c in Client.query.filter(Client.client_id.in_([u.client_id for u in updates])).all()}
    metrics = []
    for u in updates:
        c = names.get(u.client_id)
        metrics.append(
            {
                "client_id": u.client_id,
                "client_name": c.client_name if c else u.client_id[:8],
                "language": c.language if c else None,
                "backend": u.backend,
                "dataset_size": u.dataset_size,
                "local_accuracy": u.local_accuracy,
                "local_loss": u.local_loss,
                "train_seconds": u.train_seconds,
                "payload_bytes": u.payload_bytes,
            }
        )
    return metrics
