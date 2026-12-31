# Deploy the backend on Render

**Status: prepared, not deployed.** The commands below were tried on Linux with
Python 3.14.4 and PostgreSQL 16, but not on Render itself.

## How production differs

On Render, the backend runs in production mode by default, because Render sets
`RENDER=true`. Elsewhere, set `HOAXPROTEKT_ENVIRONMENT=production`.

**Never set `HOAXPROTEKT_ENVIRONMENT=development` on Render.** It overrides the default
and turns off the protections below: the server could then store its data in a temporary
SQLite file, or start again at round 0 without a warning.

In production:

- PostgreSQL is required. Without a valid `HOAXPROTEKT_DATABASE_URL`, or if the
  database cannot be reached, the server does not start. It never uses SQLite.
- A database without a global model stops the start. Only the very first installation
  can be allowed, for a limited time.
- A database with data from earlier rounds but no model is never set up again, not even
  with that permission.

If the server does not start, the last lines of its log say why.

## Settings in Render

Create the PostgreSQL database and the web service in the **same region**.

| Setting           | Value                                                           |
| ----------------- | --------------------------------------------------------------- |
| Language          | Python 3                                                        |
| Branch            | `feature/federated-backend`, after its changes are approved and pushed |
| Root directory    | `backend`                                                       |
| Build command     | `pip install --only-binary=:all: -r requirements.txt`           |
| Start command     | `uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1`  |
| Health check path | `/health`                                                       |
| Instances         | 1                                                               |
| Auto-deploy       | **Off**, so that nothing is deployed without approval           |

Environment variables:

| Variable                            | Value                                          | Secret |
| ----------------------------------- | ---------------------------------------------- | ------ |
| `PYTHON_VERSION`                    | `3.14.4`                                       | No     |
| `HOAXPROTEKT_DATABASE_URL`          | The database's **internal** URL                | Yes    |
| `HOAXPROTEKT_CLIENT_TOKEN_HASHES`   | One hash per tester, separated by commas       | Yes    |
| `HOAXPROTEKT_OPERATOR_TOKEN_HASHES` | The operator's hash                            | Yes    |
| `HOAXPROTEKT_INITIAL_MODEL_PATH`    | `/etc/secrets/model_bundle.json`               | No     |
| `FORWARDED_ALLOW_IPS`               | `none` (trust no forwarded addresses)          | No     |
| `HOAXPROTEKT_FIRST_INSTALL_UNTIL`   | Only for the first installation, see below     | No     |

- Create the tokens as described in the README under "Access tokens". Never enter the
  tokens themselves in Render, only their hashes.
- `PYTHON_VERSION` is what counts on Render. The `.python-version` file is for other
  tools, because Render may only look for it in the root of the repository.
- Do not set `HOAXPROTEKT_DATABASE_PATH`: production does not use it.

## First installation

1. Check the model file on your computer. The hash must be
   `77515A3B75D59BA80D96D12E4DF3CF21157581702F4ED13B9E514CD8805C9C8E`:

   ```powershell
   (Get-FileHash C:\path\to\model_bundle.json -Algorithm SHA256).Hash
   ```

2. Add it in Render as a **secret file** named `model_bundle.json`. Never add it to
   Git. If the content is pasted, keep the empty last line: the file ends with a line
   break, and without it the checksum is different.
3. Create a permission that ends in two hours, and set the printed value as
   `HOAXPROTEKT_FIRST_INSTALL_UNTIL`. It can be at most 24 hours ahead:

   ```powershell
   (Get-Date).ToUniversalTime().AddHours(2).ToString("yyyy-MM-ddTHH:mm:ssZ")
   ```

4. Deploy manually. The log must contain
   `Environment: production. Storage: PostgreSQL.` and
   `First installation: the round 0 model was imported.`
5. Check `/health` (200), `/model/version` (round 0) and `/model/current`
   (`threshold` 0.22).
6. Remove `HOAXPROTEKT_FIRST_INSTALL_UNTIL`. From now on, the secret file is not read
   any more.

If the log says that the file is not the expected one, upload it again. Do not change
the expected checksum to make the error disappear.

`HOAXPROTEKT_INITIAL_MODEL_SHA256` exists only for a **new** round 0 model that the AI
team officially releases for a new database.

## Restarts and new versions

The current model, round, history and waiting updates are in PostgreSQL. A restart or a
new version keeps them and never imports the round 0 file again.

During a new deployment, Render can briefly run the old and the new server together.
That is safe: updates and aggregations lock the same row in the database.

## If the server says that there is no global model

The message is `The database has no global model` or `The database has data from earlier
rounds but no global model`. Nothing was changed.

1. **Do not set the installation permission.** It would start again at round 0.
2. Check that `HOAXPROTEKT_DATABASE_URL` points to the right database. A new or expired
   database is the most likely reason.
3. If the data is lost, restore a backup into a **new, empty** database, as described in
   the README under "PostgreSQL". Keep the damaged database.
4. Set `HOAXPROTEKT_DATABASE_URL` to the restored database and deploy manually.
5. Check that `/model/version` shows the round you expect. Updates and rounds after the
   backup are lost, so testers must download the model again.

Only if there is no backup, the team can decide to start again at round 0. That is a
first installation with a new, empty database. All testers must then clear the model
stored in their extension, because its rounds do not match any more.

To go back to an earlier model in a working database, follow "Go back to an earlier
model" in the README. It uses a new, higher round number.

**Backups:** Render's free databases have no backups and expire after 30 days. Make one
with `pg_dump` after every important round and before every deployment. From your own
computer, use the database's **external** URL with `?sslmode=require`.

## Health check

`GET /health` returns 200 only if the database can be read. Otherwise it returns 503
with the code `DATABASE_UNAVAILABLE`, within about 3 seconds. A result is reused for 2
seconds, so that many requests cannot overload the database.

Render stops sending requests to a server after 15 seconds of failed checks and restarts
it after 60 seconds. If the database is down for longer, the server cannot start until
it is back. Render then retries or needs a manual deployment.

## Rate limits and IP addresses

**Use one instance with one worker.** The counters are in the memory of each process, so
two servers would allow twice as many requests. They also reset on every restart. Shared
storage for the counters, such as Redis, is not needed for this small test group. It
would be for several instances. Updates, rounds and aggregation are safe with several
instances; only the limits are not exact.

**Behind Render, users will probably look like a few shared IP addresses.** With
`FORWARDED_ALLOW_IPS=none`, Uvicorn ignores forwarded addresses, so it sees Render's
proxy instead. (Without this setting it would trust them from `127.0.0.1`.) As a result:

- Testers can share the limit of 60 reads per minute, and one person can use it up. If
  testers get 429 errors, raise `HOAXPROTEKT_READ_RATE_LIMIT`.
- Submitting updates is not affected: that limit counts per token.

**Do not set `FORWARDED_ALLOW_IPS=*` or `--forwarded-allow-ips='*'`.** Uvicorn would then
use the first address in `X-Forwarded-For`, which the sender can invent. Anyone could then
avoid the limit by sending a different address each time.

Check after the deployment, before changing anything:

1. Open `/model/version` from two different networks, for example Wi-Fi and mobile data.
   Compare the addresses in the access log.
2. Send an invented address and look at the log again. `6.6.6.6` must never appear:

   ```powershell
   Invoke-RestMethod https://YOUR-SERVICE.onrender.com/model/version -Headers @{ "X-Forwarded-For" = "6.6.6.6" }
   ```

According to Render, the `CF-Connecting-IP` header has the real address and cannot be
invented by the sender. The backend does not use it yet. That needs a small code change,
after the check above has confirmed it on the real service.
