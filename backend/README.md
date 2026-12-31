# Hoaxprotekt Backend

## Overview

Hoaxprotekt (ScamShield) is a Chrome extension that helps students spot
fraudulent internships, courses and certifications. Messages are analysed
locally in the browser. This folder contains the FastAPI backend.

**Available now**

- Phase 1: service information, health check and API documentation.
- Phase 2: receiving, validating and queueing model updates, and serving the
  global model and its version.

**Not implemented yet:** Federated Averaging (FedAvg), publishing new global
models and advancing the round.

> **Accepted is not aggregated.** An accepted update is stored in a queue. It
> has not changed the global model.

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
   python -m pip install -r requirements.txt
   ```

## Start the server

From `backend/`, with the virtual environment active:

```powershell
python -m uvicorn app.main:app --reload
```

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

One test needs the real trained model and is skipped without it. To run it too:

```powershell
$env:HOAXPROTEKT_TEST_MODEL_PATH = "C:\path\to\model_bundle.json"
python -m pytest
```

## API endpoints

| Method | Path                | Description                                  |
| ------ | ------------------- | -------------------------------------------- |
| GET    | `/`                 | Service information                          |
| GET    | `/health`           | Health check                                 |
| POST   | `/federated/update` | Submit a client's weights for the active round |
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
  "client_id": "client_A",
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
| `client_id`            | 1 to 64 characters: letters, digits, `.` `_` `:` `-`      |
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

To try it from PowerShell while the server is running (this returns 503 until a
global model exists; an accepted test update stays in the local queue until you
delete the database):

```powershell
$body = @{
    format_version = 1
    round = 0
    client_id = "client_A"
    model_id = "hoaxprotekt-logreg-v1"
    num_examples = 10
    feature_spec_version = "hoaxprotekt-hash-v1"
    weights = @{ kernel = @(0.25) * 2048; bias = 0.0 }
} | ConvertTo-Json -Depth 3 -Compress
Invoke-RestMethod http://127.0.0.1:8000/federated/update -Method Post -ContentType "application/json" -Body $body
```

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

The file is validated and imported once. If it is invalid, the reason appears in
the server log and the endpoint keeps returning 503. After a successful import,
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
| 409  | `STALE_ROUND`                | The round has already ended                     |
| 409  | `FUTURE_ROUND`               | The round has not started                       |
| 409  | `DUPLICATE_UPDATE`           | This client already submitted for this round    |
| 422  | `MALFORMED_JSON`             | The body is not valid JSON                      |
| 422  | `INVALID_REQUEST`            | A field is missing, unknown or invalid          |
| 422  | `MODEL_MISMATCH`             | Wrong `model_id`                                |
| 422  | `UNSUPPORTED_FORMAT_VERSION` | Wrong `format_version`                          |
| 422  | `FEATURE_SPEC_MISMATCH`      | Wrong `feature_spec_version`                    |
| 422  | `NUM_EXAMPLES_TOO_LARGE`     | `num_examples` is over the configured limit     |
| 422  | `WEIGHT_OUT_OF_RANGE`        | A weight is over the configured limit           |
| 500  | `INTERNAL_ERROR`             | Unexpected server error, with no internal details |
| 503  | `MODEL_NOT_INITIALIZED`      | No valid global model is available yet          |

Other HTTP errors, such as an unknown path, use `HTTP_<status>` as the code.

`INVALID_REQUEST` also has `details`, a list of up to 10 field problems.
Submitted values are never repeated in errors. All 409 errors also include the
rounds:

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
- Accepting an update never advances the round. A later phase will do that when
  it publishes a new global model.
- Each `client_id` can submit once per round. The first update is kept and later
  ones are rejected. The database enforces this, even for simultaneous requests.

## Storage

Accepted updates are saved in SQLite at `backend/data/hoaxprotekt.db`, so they
survive restarts. Git ignores this file. For each update it stores the update
ID, model ID, round, client ID, example count, format and feature versions,
weights (as `float32`) and time received.

To start again with an empty queue, stop the server, back up the `backend/data`
folder, and then rename `hoaxprotekt.db` as shown in "If the database holds a
model in the older layout". The stored model state starts again too, and the
initial model is imported at the next start.

Optional settings, set in PowerShell before starting the server:

| Variable                         | Default                     |
| -------------------------------- | --------------------------- |
| `HOAXPROTEKT_DATABASE_PATH`      | `data/hoaxprotekt.db`       |
| `HOAXPROTEKT_INITIAL_MODEL_PATH` | `models/initial_model.json` |
| `HOAXPROTEKT_MAX_NUM_EXAMPLES`   | `1000`                      |
| `HOAXPROTEKT_MAX_ABS_WEIGHT`     | `100`                       |

The default paths are inside `backend/`.

## Privacy and limitations

- The update API has no field for messages, feature vectors, dataset records or
  labels, and rejects unknown fields.
- Weights are not fully private. In some cases they can reveal information about
  the data they were trained on. Differential privacy and secure aggregation are
  not implemented.
- `client_id` is an identifier, **not proof of identity**. There is no
  authentication, so one person can submit under several IDs. Clients should use
  a random ID and never a name or email address.
- A valid update can still be harmful. The weight limit blocks extreme values,
  but nothing checks whether the weights are honest or useful.
- There is no request size limit, rate limit or HTTPS. This is a hackathon
  prototype for local use and should not be exposed to the internet as it is.
