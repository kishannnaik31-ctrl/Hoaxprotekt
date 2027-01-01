# Hoaxprotekt Backend

## Overview

Hoaxprotekt (ScamShield) is a Chrome extension that helps students spot
fraudulent internships, courses and certifications. Messages are analysed
locally in the browser. This folder contains the FastAPI backend.

**Available now**

- Phase 1: service information, health check and API documentation.
- Phase 2: receiving, validating and queueing model updates, and serving the
  global model and its version.
- Phase 3: loading the trained model, and Federated Averaging (FedAvg) started by
  an operator.
- Cloud: access tokens, request limits and PostgreSQL storage. The backend has been
  deployed on Render's free plan since 31 December 2026, with the round 0 model. Real
  client updates and aggregation have **not** been tested there. See
  [DEPLOYMENT.md](DEPLOYMENT.md).

> **Accepted is not aggregated.** An accepted update waits in a queue until an
> operator aggregates the round.

> **Tested with simulated clients only.** The backend tests create their own
> client updates. They do not show that the extension can train or submit real
> updates.

## Agreed model

| Property              | Value                                  |
| --------------------- | -------------------------------------- |
| Model ID              | `hoaxprotekt-logreg-v1`                |
| Model type            | `logistic_regression`                  |
| Feature specification | `hoaxprotekt-hash-v1`                  |
| Input                 | 2048 features, `float32`               |
| Output                | Scam probability, threshold read from the bundle |

Trainable parameters, in order (2049 in total):

| Parameter | Keras shape | In JSON                                |
| --------- | ----------- | -------------------------------------- |
| `kernel`  | `(2048, 1)` | Flat list of 2048 numbers, bucket 0 to 2047 |
| `bias`    | `(1,)`      | One number                             |

## Setup (Windows)

You need PowerShell, Git and Python (developed and tested with 3.14). Run these
from the repository root.

1. Go to the backend folder:

   ```powershell
   cd backend
   ```

2. Create the virtual environment (first time only):

   ```powershell
   python -m venv venv
   ```

3. Activate it:

   ```powershell
   .\venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks the script, allow it for the current window only, then
   activate again:

   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
   ```

4. Install the dependencies:

   ```powershell
   python -m pip install -r requirements-dev.txt
   ```

   This includes the test tools. A production server only needs `requirements.txt`. All
   versions are fixed in these two files.

## Start the server

From `backend/`, with the virtual environment active:

```powershell
python -m uvicorn app.main:app --reload
```

Reading works immediately. Submitting updates and aggregating need tokens: see
"Access tokens" below.

The server runs at http://127.0.0.1:8000. Press `Ctrl+C` to stop it.

- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc

## Run the tests

From `backend/`, with the virtual environment active:

```powershell
python -m pytest
```

Use `python -m pytest` rather than plain `pytest`, so that Python can find the
`app` package. Tests use temporary databases and never touch development data.

Two tests need the real trained model and are skipped without it. To run them too:

```powershell
$env:HOAXPROTEKT_TEST_MODEL_PATH = "C:\path\to\model_bundle.json"
python -m pytest
```

The tests use SQLite. To run the same tests on a real PostgreSQL server, give them
an empty test database. Each test creates its own schema and removes it afterwards:

```powershell
$env:HOAXPROTEKT_TEST_DATABASE_URL = "postgresql://postgres@127.0.0.1:5432/hoax_test"
python -m pytest
```

## Access tokens

| Endpoint                                  | Needs          |
| ----------------------------------------- | -------------- |
| `POST /federated/update`                  | Client token   |
| `POST /federated/aggregate`               | Operator token |
| All `GET` endpoints                       | Nothing        |

Send the token in a header: `Authorization: Bearer <token>`. A client token cannot
start an aggregation, and the operator token cannot submit updates. If no tokens are
set, both POST endpoints refuse every request.

The server only knows SHA-256 hashes of the tokens. Create one token for each tester
and one for the operator:

```powershell
python -c "import hashlib, secrets; t = secrets.token_urlsafe(32); print('Token:', t); print('Hash: ', hashlib.sha256(t.encode()).hexdigest())"
```

Always create tokens this way: a short or guessable token could be found from its
hash. Give the token to one person privately, and set the hashes before starting the
server. Every client token belongs to exactly one client ID:

```powershell
$env:HOAXPROTEKT_CLIENT_TOKENS = "client-1=hash-1,client-2=hash-2,client-3=hash-3"
$env:HOAXPROTEKT_OPERATOR_TOKEN_HASHES = "operator-hash"
```

Tell each tester their client ID together with their token. An update with any other
`client_id` is refused with HTTP 403 (`CLIENT_ID_MISMATCH`), and nothing is stored.

Rules for `HOAXPROTEKT_CLIENT_TOKENS`:

- Pairs of `client_id=hash`, separated by commas. Spaces around them are ignored. Do
  not add quotes, semicolons or a comma at the end.
- Client IDs have 1 to 64 letters, digits, `.` `_` `:` or `-`. Capitals matter. Never
  use names or email addresses.
- Every client ID and every hash can appear only once, and no client can have the
  operator's hash.

If a rule is broken, the server does not start. The error never shows the value.

The older variable `HOAXPROTEKT_CLIENT_TOKEN_HASHES` is not used any more, because it
did not say which client a token belongs to. If only that one is set, a production
server does not start, and a development server refuses every update. DEPLOYMENT.md
explains how to change a running server.

- To replace a token, replace the hash of that client ID, restart and give out the new
  token. The old one stops working at once. The client ID keeps its update in the
  current round. To cancel a token, remove its pair and restart. An update that was
  already accepted stays in the queue.
- **Never put a token in the extension's code or in Git.** Anyone can read the code
  of an extension. For testing, each tester should paste their own token into the
  extension's options page.
- This is access control for a small test group, not production security. A tester
  can share their token or send harmful weights, and a person with several tokens
  still counts as several clients.

## Request limits

- A POST body can have at most 128 KB. Reading stops as soon as it is larger.
- Each token can send 10 POST requests per minute, including refused ones.
- Each IP address can send 60 requests per minute to the model and status endpoints.
  `/` and `/health` have no limit.
- Requests with a wrong token are limited per IP address and never use up the limit of
  a valid token.

Over the limit, the answer is HTTP 429 with a `Retry-After` header in seconds. The
limits count in fixed one-minute windows, so a client can briefly send up to twice the
limit where two windows meet. The counters are in memory: they reset on a restart, and
every server process has its own.

Behind a hosting provider's proxy, all users can appear to have the same IP address and
then share one limit. Do not simply trust forwarded addresses, because they can be faked.
See "Rate limits and IP addresses" in [DEPLOYMENT.md](DEPLOYMENT.md).

## API endpoints

| Method | Path                | Description                                  |
| ------ | ------------------- | -------------------------------------------- |
| GET    | `/`                 | Service information                          |
| GET    | `/health`           | Health check, including the database         |
| POST   | `/federated/update` | Submit a client's weights for the active round |
| POST   | `/federated/aggregate` | Operator only: average the round and publish the next model |
| GET    | `/federated/status` | Active round and number of queued updates    |
| GET    | `/model/current`    | Download the full global model               |
| GET    | `/model/version`    | Model ID, format version and active round    |

### POST /federated/update

Send the client's full local weights after training, not the difference from the
global model.

```json
{
  "format_version": 1,
  "round": 0,
  "client_id": "client-1",
  "model_id": "hoaxprotekt-logreg-v1",
  "num_examples": 10,
  "feature_spec_version": "hoaxprotekt-hash-v1",
  "weights": {
    "kernel": [],
    "bias": 0.0
  }
}
```

The empty `kernel` only shows the structure. A real request needs exactly 2048
numbers.

| Field                  | Rule                                                      |
| ---------------------- | --------------------------------------------------------- |
| `format_version`       | Must be `1`                                               |
| `round`                | Must be the active round                                  |
| `client_id`            | The client ID that belongs to the token                   |
| `model_id`             | Must be `hoaxprotekt-logreg-v1`                           |
| `num_examples`         | Whole number from 1 to the configured limit (default 1000) |
| `feature_spec_version` | Must be `hoaxprotekt-hash-v1`                             |
| `weights.kernel`       | Exactly 2048 finite numbers within the weight limit       |
| `weights.bias`         | One finite number within the weight limit                 |

The weight limit is configurable. By default every weight must be between -100
and 100, so that one extreme update cannot dominate the averaged model.

Unknown fields are rejected. Strings and booleans are never converted to
numbers.

Updates are also rejected with HTTP 503 until a global model exists, because
clients must all train from the same starting model.

Success, HTTP 202:

```json
{
  "status": "accepted",
  "update_id": "generated-update-id",
  "model_id": "hoaxprotekt-logreg-v1",
  "round": 0,
  "message": "Update accepted and queued for aggregation."
}
```

To try it from PowerShell on your own computer while the server is running, set `$token`
to the token of `client-1` first. This returns 503 until a global model exists. An
accepted test update stays in the local queue until you delete the database:

```powershell
$body = @{
    format_version = 1
    round = 0
    client_id = "client-1"
    model_id = "hoaxprotekt-logreg-v1"
    num_examples = 10
    feature_spec_version = "hoaxprotekt-hash-v1"
    weights = @{ kernel = @(0.25) * 2048; bias = 0.0 }
} | ConvertTo-Json -Depth 3 -Compress
Invoke-RestMethod http://127.0.0.1:8000/federated/update -Method Post -Headers @{ Authorization = "Bearer $token" } -ContentType "application/json" -Body $body
```

### POST /federated/aggregate

For the operator only. The extension must not call it. It averages the updates of
the active round, publishes the result as the next round and deletes the updates.

```json
{ "round": 0 }
```

Success, HTTP 200:

```json
{
  "status": "aggregated",
  "model_id": "hoaxprotekt-logreg-v1",
  "aggregated_round": 0,
  "current_round": 1,
  "clients": 3,
  "total_examples": 100
}
```

From PowerShell while the server is running, with `$token` set to the operator token:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/federated/aggregate -Method Post -Headers @{ Authorization = "Bearer $token" } -ContentType "application/json" -Body '{"round": 0}'
```

At least 3 accepted updates are needed. With fewer, the updates are kept and the
answer is HTTP 409:

```json
{
  "code": "NOT_ENOUGH_UPDATES",
  "message": "This round does not have enough updates yet. The queued updates were kept.",
  "pending_updates": 2,
  "required_updates": 3
}
```

Repeating a request is harmless: a finished round returns `STALE_ROUND`. See
"Federated Averaging" below for the details.

### GET /federated/status

```json
{
  "model_id": "hoaxprotekt-logreg-v1",
  "current_round": 0,
  "pending_updates": 0,
  "aggregation_status": "not_started"
}
```

`aggregation_status` is `pending` when updates are waiting, otherwise
`not_started`.

### GET /model/version

```json
{
  "model_id": "hoaxprotekt-logreg-v1",
  "format_version": 1,
  "round": 0,
  "feature_spec_version": "hoaxprotekt-hash-v1"
}
```

### GET /model/current

```json
{
  "format": "hoaxprotekt.linear-model",
  "format_version": 1,
  "model_type": "logistic_regression",
  "feature_spec_version": "hoaxprotekt-hash-v1",
  "feature_dim": 2048,
  "dtype": "float32",
  "threshold": 0.22,
  "weights": {
    "kernel": [],
    "bias": -3.4874656200408936
  },
  "metadata": {
    "round": 0,
    "created_by": "training",
    "notes": "Phase 2 first linear model; features=hoaxprotekt-hash-v1; threshold selected on validation split"
  }
}
```

This is the AI team's canonical bundle, returned with the same fields and values
as the file that was loaded. A real response always contains 2048 kernel values.

- `threshold` comes from the bundle. The backend has no default for it, and
  clients must read it from here. Flag a message when its scam probability is
  greater than or equal to `threshold`.
- `metadata.created_by` is `training` or `fedavg`. `metadata.notes` is optional
  and is left out if the bundle has none.
- The bundle has no `model_id`. That field is only used by the update API and
  the version and status endpoints.
- Unknown fields and duplicate JSON keys are rejected.

**Until trained weights exist, this returns HTTP 503 with
`MODEL_NOT_INITIALIZED`, and so does submitting an update.** The backend never
invents weights.

### Load the trained model

The model file is not in Git. Get `model_bundle.json` from the AI team, then:

1. Check that the file is the original one. For the round 0 model, this must
   print `77515A3B75D59BA80D96D12E4DF3CF21157581702F4ED13B9E514CD8805C9C8E`:

   ```powershell
   (Get-FileHash C:\path\to\model_bundle.json -Algorithm SHA256).Hash
   ```

2. Save it as `backend/models/initial_model.json` (create the `models` folder;
   Git ignores JSON files in it). Or leave it where it is and set its path
   before starting the server:

   ```powershell
   $env:HOAXPROTEKT_INITIAL_MODEL_PATH = "C:\path\to\model_bundle.json"
   ```

3. Start or restart the server. The `round` in the file must be `0`.

The file is checked and imported once. Its SHA-256 must match the agreed model. If
anything is wrong, the reason appears in the server log and the endpoint keeps returning
503. In production, the server does not start at all; see
[DEPLOYMENT.md](DEPLOYMENT.md). To try another model file on your computer, set
`HOAXPROTEKT_INITIAL_MODEL_SHA256` to its hash. After a successful import,
changing the file has no effect: the stored model is used.

### If the database holds a model in the older layout

Models stored in the older layout (with `feature_spec` and `decision_threshold`)
are **not compatible** with this version. The server then stops during startup
with a `ValidationError` for `ModelBundle`. It never converts, resets or deletes
the database: you decide what happens to it.

To recover, back up first and then start with a new database. Nothing is deleted
in these steps. If you set `HOAXPROTEKT_DATABASE_PATH`, use that file instead.
Run them from `backend/`:

1. Stop the server.
2. Back up the whole data folder. If `data-backup` already exists, use another
   name here and in step 3:

   ```powershell
   Copy-Item data data-backup -Recurse -ErrorAction Stop
   ```

3. Check the backup. Both lines must show the same hash:

   ```powershell
   Get-FileHash data\hoaxprotekt.db, data-backup\hoaxprotekt.db
   ```

4. Only if the hashes match, set the old database aside:

   ```powershell
   Rename-Item data\hoaxprotekt.db hoaxprotekt-old-layout.db
   ```

5. Follow "Load the trained model" above. The server creates a new database at
   round 0 and imports the model.

The new database starts with an empty queue. Updates queued in the old one stay
in the backup and are not carried over. Keep the backup until you are sure
nobody needs them.

## Errors

Every error has a `code` and a `message`:

| HTTP | Code                         | Meaning                                         |
| ---- | ---------------------------- | ----------------------------------------------- |
| 401  | `UNAUTHORIZED`               | The bearer token is missing or wrong            |
| 403  | `CLIENT_ID_MISMATCH`         | The token belongs to another `client_id`        |
| 409  | `STALE_ROUND`                | The round has already ended                     |
| 409  | `FUTURE_ROUND`               | The round has not started                       |
| 409  | `DUPLICATE_UPDATE`           | This client already submitted for this round    |
| 409  | `NOT_ENOUGH_UPDATES`         | Too few updates to aggregate the round          |
| 413  | `REQUEST_TOO_LARGE`          | The body is larger than 128 KB                  |
| 422  | `MALFORMED_JSON`             | The body is not valid JSON                      |
| 422  | `INVALID_REQUEST`            | A field is missing, unknown or invalid          |
| 422  | `MODEL_MISMATCH`             | Wrong `model_id`                                |
| 422  | `UNSUPPORTED_FORMAT_VERSION` | Wrong `format_version`                          |
| 422  | `FEATURE_SPEC_MISMATCH`      | Wrong `feature_spec_version`                    |
| 422  | `NUM_EXAMPLES_TOO_LARGE`     | `num_examples` is over the configured limit     |
| 422  | `WEIGHT_OUT_OF_RANGE`        | A weight is over the configured limit           |
| 429  | `RATE_LIMITED`               | Too many requests; see the `Retry-After` header |
| 500  | `INTERNAL_ERROR`             | Unexpected server error, with no internal details |
| 503  | `MODEL_NOT_INITIALIZED`      | No valid global model is available yet          |
| 503  | `DATABASE_UNAVAILABLE`       | `/health` could not read the database           |

Other HTTP errors, such as an unknown path, use `HTTP_<status>` as the code.

`INVALID_REQUEST` also has `details`, a list of up to 10 field problems.
Submitted values are never repeated in errors. `NOT_ENOUGH_UPDATES` has
`pending_updates` and `required_updates`. All other 409 errors include the rounds:

```json
{
  "code": "STALE_ROUND",
  "message": "This update is for a round that has ended. Download the current model and train again.",
  "submitted_round": 2,
  "current_round": 3
}
```

## Rounds and duplicates

- The active round is stored in one place, the `model_state` table, and every
  endpoint reads it from there. It starts at 0.
- Only updates for the active round are accepted.
- Accepting an update never advances the round. Only a successful aggregation
  does: updates trained from round 0 produce the round 1 model, and so on.
- Clients must send the `metadata.round` of the model they trained from.
- Each `client_id` can submit once per round. The first update is kept and later
  ones are rejected. The database enforces this, even for simultaneous requests.

## Federated Averaging

For clients `k` with `n_k = num_examples` and `N` = the sum of all `n_k`:

```text
kernel[i] = sum(n_k * kernel_k[i]) / N     for i = 0 to 2047
bias      = sum(n_k * bias_k) / N
```

Sums use `float64` in ascending `client_id` order. The result is converted to
`float32`.

One database transaction does all of this: check the stored updates, average them,
save the previous model, publish the new one, read it back to verify it, and
delete the used updates. If any step fails, or the server stops midway, the old
model stays active and every update is kept.

The new model keeps every field of the previous one, including `threshold`. Only
the weights and `metadata` change (`created_by` becomes `fedavg`).

**A successful aggregation does not mean the new model is more accurate.** The
backend has no test data. The new model is active immediately; the AI team
evaluates it afterwards against the round 0 model.

There is no timeout and no automatic aggregation. The minimum of 3 clients is a
rule for the demo, not a privacy guarantee.

### Go back to an earlier model

Every previous global model is kept in the `aggregations` table. There is no
automatic rollback. An earlier model must be published again under a **new, higher
round number**; the round never goes backwards. Otherwise, clients could mix up two
different models with the same round.

Run these steps from `backend/` with the virtual environment active. If you set
`HOAXPROTEKT_DATABASE_PATH` or `HOAXPROTEKT_DATABASE_URL`, set it in this window too.
For another SQLite file, back up that file instead. For PostgreSQL, replace steps 2
and 3 with the backup under "PostgreSQL" below.

1. Stop the server.
2. Back up the data folder. If `data-backup` already exists, use another name here
   and in step 3:

   ```powershell
   Copy-Item data data-backup -Recurse -ErrorAction Stop
   ```

3. Check the backup. Both lines must show the same hash:

   ```powershell
   Get-FileHash data\hoaxprotekt.db, data-backup\hoaxprotekt.db
   ```

4. Only if the backup is good, publish the earlier model again. Set `GOOD_ROUND` to
   the round in which that model was active (0 is the original trained model). The
   model being replaced is saved in the history too. Updates waiting in the active
   round are deleted, because they were trained from the model being replaced:

   ```powershell
   @'
   GOOD_ROUND = 0

   import json
   from datetime import datetime, timezone
   from app.config import Settings
   from app.schemas import ModelBundle
   from app.storage import open_store

   store = open_store(Settings.from_env())
   store.initialize()
   with store._write_transaction() as db:
       current, active = db.execute(
           "SELECT current_round, bundle_json FROM model_state").fetchone()
       saved = db.execute(
           "SELECT previous_bundle_json FROM aggregations WHERE round = ?",
           (GOOD_ROUND,)).fetchone()
       if saved is None:
           raise SystemExit("No saved model for that round. Nothing was changed.")
       model = json.loads(saved[0])
       model["metadata"].update(
           round=current + 1, notes=f"Restored from round {GOOD_ROUND}")
       ModelBundle.model_validate(model)
       db.execute("INSERT INTO aggregations VALUES (?, ?, 0, 0, ?)",
                  (current, active, datetime.now(timezone.utc).isoformat()))
       db.execute("DELETE FROM model_updates WHERE round = ?", (current,))
       db.execute("UPDATE model_state SET current_round = ?, bundle_json = ?",
                  (current + 1, json.dumps(model)))
   store.close()
   print(f"Round {GOOD_ROUND} model published as round {current + 1}.")
   '@ | python -
   ```

5. Start the server and check `GET /model/current`.

The backup can contain client updates. Delete it once you are sure that the
restored model works.

## Storage

By default, accepted updates are saved in SQLite at `backend/data/hoaxprotekt.db`, so
they survive restarts. For the cloud, use PostgreSQL (below). Git ignores this file. For each update it stores the update
ID, model ID, round, client ID, example count, format and feature versions,
weights (as `float32`) and time received.

A successful aggregation deletes the updates it used. What remains, in the
`aggregations` table, is the round, the previous global model, the number of
clients and examples, and the time. It holds no client IDs or individual weights,
and neither does the server log.

SQLite's `secure_delete` option is on, so deleted updates are overwritten inside
the database file. This does **not** guarantee complete erasure: copies can remain
in backups, in temporary files or on the disk itself.

To start again with an empty SQLite queue, stop the server, back up the `backend/data`
folder, and then rename `hoaxprotekt.db` as shown in "If the database holds a
model in the older layout". The stored model state starts again too, and the
initial model is imported at the next start.

### PostgreSQL

Set `HOAXPROTEKT_DATABASE_URL` to use PostgreSQL instead of the SQLite file. The
server log shows which storage is active. The URL contains a password: never commit it
or share it.

```powershell
$env:HOAXPROTEKT_DATABASE_URL = "postgresql://USER:PASSWORD@HOST/DATABASE"
```

- The tables are created at the first start. The API, FedAvg and stored data are the
  same as with SQLite. Existing SQLite data is not copied.
- If you connect over the internet, add `?sslmode=require` to the URL.
- Updates and aggregations lock the `model_state` row, so only one of them runs at a
  time, even with several servers. A request that waits longer than 10 seconds for the
  lock fails with HTTP 500 and changes nothing.
- If the connection breaks at the very end of an aggregation, the operator may get an
  error although it was saved. Check `GET /federated/status` before trying again.
  Trying again is safe: a finished round returns `STALE_ROUND`.
- In development, a new or empty database starts again at round 0 if the model file is
  present. In production, the server refuses to start with one; see
  [DEPLOYMENT.md](DEPLOYMENT.md).

**Deleted updates are not erased immediately.** PostgreSQL has nothing like
`secure_delete`. After an aggregation, the used updates can no longer be read through
the backend. Their client IDs and weights can still remain for an unknown time in the
database files, the write-ahead log, replicas and the provider's backups. This project
does **not** guarantee physical erasure with either database.

To back up, stop the server and use `pg_dump` (its version must not be older than the
database server's). Then check that the file can be read:

```powershell
pg_dump --format=custom --no-owner --file="$HOME\hoaxprotekt.dump" $env:HOAXPROTEKT_DATABASE_URL
pg_restore --list "$HOME\hoaxprotekt.dump"
```

To restore, create a new, empty database, load the file into it, and then change
`HOAXPROTEKT_DATABASE_URL` to the new database. The old one stays untouched:

```powershell
pg_restore --no-owner --exit-on-error --dbname="postgresql://USER:PASSWORD@HOST/NEW_DATABASE" "$HOME\hoaxprotekt.dump"
```

Backups contain any updates that were waiting. Do not commit them, and delete them when
they are no longer needed.

### Settings

Set these in PowerShell before starting the server:

| Variable                         | Default                     |
| -------------------------------- | --------------------------- |
| `HOAXPROTEKT_ENVIRONMENT`        | `development`; on Render `production` |
| `HOAXPROTEKT_DATABASE_PATH`      | `data/hoaxprotekt.db`       |
| `HOAXPROTEKT_DATABASE_URL`       | Not set (SQLite is used)    |
| `HOAXPROTEKT_INITIAL_MODEL_PATH` | `models/initial_model.json` |
| `HOAXPROTEKT_INITIAL_MODEL_SHA256` | The agreed round 0 model  |
| `HOAXPROTEKT_FIRST_INSTALL_UNTIL` | Not set (production only)  |
| `HOAXPROTEKT_MAX_NUM_EXAMPLES`   | `1000`                      |
| `HOAXPROTEKT_MAX_ABS_WEIGHT`     | `100`                       |
| `HOAXPROTEKT_MIN_CLIENTS`        | `3` (at least 2)            |
| `HOAXPROTEKT_CLIENT_TOKENS`      | None (updates are refused)  |
| `HOAXPROTEKT_OPERATOR_TOKEN_HASHES` | None (aggregation is refused) |
| `HOAXPROTEKT_MAX_BODY_BYTES`     | `131072` (128 KB)           |
| `HOAXPROTEKT_WRITE_RATE_LIMIT`   | `10` per minute and token   |
| `HOAXPROTEKT_READ_RATE_LIMIT`    | `60` per minute and IP address |

The default paths are inside `backend/`.

## Privacy and limitations

- The update API has no field for messages, feature vectors, dataset records or
  labels, and rejects unknown fields.
- Weights are not fully private. In some cases they can reveal information about
  the data they were trained on, such as words in a message. The server can read
  every update until the round is aggregated. Differential privacy and secure
  aggregation are not implemented, and FedAvg alone does not guarantee privacy.
- `client_id` is an identifier, **not proof of identity**. Each token works for one
  client ID only, but tokens can be shared. The IDs stay the same in every round, so
  the operator can link a tester's updates while they are waiting. Never use a name or
  email address.
- A valid update can still be harmful. The weight limit blocks extreme values,
  but nothing checks whether the weights are honest or useful. One bad client can
  spoil a round.
- Uvicorn's access log contains IP addresses. The backend never logs tokens, their
  hashes, client IDs or weights.
- The backend has no HTTPS of its own. Tokens must only be sent over HTTPS, which the
  hosting provider has to supply.
- This is a hackathon prototype on a free hosting plan. Only reading, and refusing
  missing and made-up tokens, were tested in the cloud. Real client updates and
  aggregation were only tested locally, with simulated clients.
