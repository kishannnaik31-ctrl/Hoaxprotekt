# Deploy the backend on Render

**Status: deployed on Render's free plan since 31 December 2026**, at
https://hoaxprotekt-backend.onrender.com, with PostgreSQL 16 and the round 0 model. The
free database expires on **30 January 2027**.

| Tested on the live server                          | Not tested there yet         |
| -------------------------------------------------- | ---------------------------- |
| HTTPS, `/health`, model and status endpoints       | A real client update         |
| Round 0 has exactly the AI team's weights          | A real aggregation           |
| The model is still there after a restart           | The HTTP 403 for a wrong `client_id` |
| Missing and made-up tokens are refused (HTTP 401)  | Restoring a backup           |

The live server runs commit `2a32422`. It accepts every valid client token for every
client ID until a version with `HOAXPROTEKT_CLIENT_TOKENS` is deployed. Update this
section after every deployment.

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
| `HOAXPROTEKT_CLIENT_TOKENS`         | `client-1=<hash>,client-2=<hash>,client-3=<hash>` | Yes |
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
   Git. Render can remove the line break at the end of the file, which changes the
   checksum. See "If the checksum of the secret file is wrong" below.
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

### If the checksum of the secret file is wrong

The server then stops and the log says `is not the expected file`. Nothing is imported.
**Do not change the expected checksum** to make the error disappear.

This happened in the first deployment on 31 December 2026. The model file ends with a
line break, and Render had removed it from the pasted secret file. The weights were
correct, but the checksum of the file was different. It was solved like this:

1. Be sure that the missing line break is the only difference. The log shows the
   checksum that the server found. For the round 0 file without its line break, it
   starts with `c9a75557`. For any other value, upload the file again.
2. For the installation only, use this start command. It writes a copy with the line
   break:

   ```
   { cat /etc/secrets/model_bundle.json; echo; } > /tmp/model_bundle.json && uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1
   ```

3. Set `HOAXPROTEKT_INITIAL_MODEL_PATH` to `/tmp/model_bundle.json` and deploy. The
   server still checks the copy against the original checksum.
4. After the import, put the normal start command and `/etc/secrets/model_bundle.json`
   back, remove `HOAXPROTEKT_FIRST_INSTALL_UNTIL` and deploy again.

`HOAXPROTEKT_INITIAL_MODEL_SHA256` exists only for a **new** round 0 model that the AI
team officially releases for a new database.

## Restarts and new versions

The current model, round, history and waiting updates are in PostgreSQL. A restart or a
new version keeps them and never imports the round 0 file again.

During a new deployment, Render can briefly run the old and the new server together.
That is safe: updates and aggregations lock the same row in the database.

## Change from HOAXPROTEKT_CLIENT_TOKEN_HASHES to HOAXPROTEKT_CLIENT_TOKENS

Older versions accepted every token for every client ID. The new version needs
`HOAXPROTEKT_CLIENT_TOKENS` and does not start with only the old variable. The tokens
themselves stay the same.

1. Check that `/federated/status` shows no waiting updates. Updates that an older
   version accepted are still counted, whoever sent them. If there are finished rounds
   or waiting updates, make a backup first.
2. In Render, add `HOAXPROTEKT_CLIENT_TOKENS`. The format is in the README under "Access
   tokens". Keep the old variable: the old version still needs it, and ignores the new
   one. Use **Save only**, so that nothing is deployed yet.
3. Deploy the new version manually.
4. Check `/health`, `/model/version` (the same round as before) and that
   `POST /federated/update` without a token returns 401. The log must not contain
   `HOAXPROTEKT_CLIENT_TOKENS is not set`. Look at `/federated/status` again: the old
   version can still accept updates while the new one starts.
5. Tell every tester their client ID. Other IDs now get HTTP 403.
6. Remove the old variable once you are sure that you will not go back.

If the server does not start, the last lines of its log name the broken rule, never the
value. Render keeps the previous version running if a new one fails to start.

### Go back to the version before this change

**Going back brings the security problem back:** one token works for every client ID
again, so one person can count as several clients. Do it only if the new version does
not work, and only for a short time.

There are two ways:

- **Render's Rollback button.** Choose the deployment from **31 December 2026, 7:33 PM**
  (India time), which is known to work. Do not choose the one from 7:30 PM: it has the
  temporary start command of the first installation. Render uses the environment
  variables and the start command of the chosen deployment, also if the old variable
  was removed since. The saved settings do not change, and the next normal deployment
  uses them again.
- **Deploy commit `2a32422` manually.** This uses the variables that are saved now, so
  `HOAXPROTEKT_CLIENT_TOKEN_HASHES` must still be set. Without it, the server starts
  but refuses every update.

Neither way changes the database: the round, the model and the waiting updates stay.

**Before the next aggregation, review the waiting updates.** Updates that were accepted
while the old version was running stay in the queue and count, also after the new
version is back. The server does not store which token sent an update, so the database
cannot show whether the sender was the right one. Compare the client IDs and times with
what each tester says they sent. If anything is unclear, do not aggregate.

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

## Cold starts and temporary 502 errors

A free web service stops after about 15 minutes without requests. The next request
starts it again. On 1 January 2027 this took about 20 seconds, and some requests before
that got HTTP 502 at once, with an HTML page instead of JSON. Render says that it takes
about one minute. Nothing is lost: the data is in PostgreSQL.

Clients such as the extension should:

- Treat 502, 503, 504, timeouts and answers that are not JSON as temporary. Wait and try
  again after about 5, 10, 20 and 40 seconds, each with a small random difference, and
  then stop until later. Allow about 60 seconds for one request.
- After a 429, wait as long as the `Retry-After` header says.
- Not repeat a request after 400, 401, 403, 409, 413 or 422: the answer stays the same.
- Keep detecting scams with the last downloaded model while the server cannot be reached.

Sending the same update again is safe. If the first attempt was stored, the answer is
409 `DUPLICATE_UPDATE`, and it counts only once. The operator should check
`/federated/status` before repeating an aggregation. Before a demo, open `/health` a few
minutes early.

## Rate limits and IP addresses

**Use one instance with one worker.** The counters are in the memory of each process, so
two servers would allow twice as many requests. They also reset on every restart. Shared
storage for the counters, such as Redis, is not needed for this small test group. It
would be for several instances. Updates, rounds and aggregation are safe with several
instances; only the limits are not exact.

**Behind Render, different users can look like one IP address.** With
`FORWARDED_ALLOW_IPS=none`, Uvicorn ignores forwarded addresses, so it sees Render's
proxy instead. The live log showed requests from outside as `127.0.0.1`. (Without this
setting, Uvicorn would trust forwarded addresses from there.) As a result:

- Testers can share the limit of 60 reads per minute, and one person can use it up. If
  testers get 429 errors, raise `HOAXPROTEKT_READ_RATE_LIMIT`.
- Submitting updates is not affected: that limit counts per token.

**Do not set `FORWARDED_ALLOW_IPS=*` or `--forwarded-allow-ips='*'`.** Uvicorn would then
use the first address in `X-Forwarded-For`, which the sender can invent. Anyone could then
avoid the limit by sending a different address each time.

These checks have not been done yet. Do them before changing anything:

1. Open `/model/version` from two different networks, for example Wi-Fi and mobile data.
   Compare the addresses in the access log.
2. Send an invented address and look at the log again. `6.6.6.6` must never appear:

   ```powershell
   Invoke-RestMethod https://YOUR-SERVICE.onrender.com/model/version -Headers @{ "X-Forwarded-For" = "6.6.6.6" }
   ```

According to Render, the `CF-Connecting-IP` header has the real address and cannot be
invented by the sender. The backend does not use it yet. That needs a small code change,
after the check above has confirmed it on the real service.
