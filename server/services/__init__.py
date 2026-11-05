"""
server/services
===============
Federated-learning coordination engine (SDS 3.1.2 / 3.2.1, SRS US-07..US-13,
UC-10b, NFR-R01/R05/R07), split by responsibility:

    common    shared constants and small database helpers
    config    validation of the settings a person may choose
    rounds    round state machine: client selection, timeouts, FedAvg, evaluation
    sessions  the shared training (create / activate / find the running one)
    clients   join, pause/resume and leave
    updates   receiving a client's weights (privacy layer included)
    views     what one client polls: round view, data shard, global model
    overview  what the dashboards read: global summary and per-client results

Dependency direction (no cycles):
    common <- config <- rounds <- sessions <- clients
    common <- updates, views, overview   (they call rounds / sessions)

DESIGN RULES
  * ALL state lives in the database (sessions, rounds, updates, checkpoints).
    Nothing is kept in process memory, so it is correct with several gunicorn
    workers/threads and survives a Render restart (NFR-R01/R05/R07).
  * No background thread is needed: round timeouts and the aggregation itself
    are triggered lazily by the clients' polling calls.  Aggregation is
    claimed with an atomic `UPDATE ... WHERE state IN (open, collecting)` so
    it runs exactly once even if two requests race.
  * Round state machine (SDS): open -> collecting -> aggregating -> complete
    (+ failed when the participation threshold could not be met).

HOW CLIENTS TAKE PART
  * There is ONE shared training at a time.  The first client that presses
    "Start Training" creates it; every later client that presses "Start
    Training" simply joins it - no expected number of clients, no waiting.
  * A newcomer is put into the NEXT round, never into the one that is already
    running, and only once its browser has loaded the model and its data
    ("ready").  Clients that are already training never wait for a newcomer.
  * A round is aggregated as soon as every client that is really working on it
    has submitted (or the fixed round timeout ran out).  One client is enough.
  * Rounds and data partitioning are PER CLIENT: every client takes part in
    exactly the number of rounds it asked for, on its own data split, then
    finishes while the others carry on.  The training ends when no online
    client wants another round.
  * Learning rate / epochs / batch size / timeout / client selection are fixed
    in server/training_settings.py and cannot be changed from the browser.
"""
