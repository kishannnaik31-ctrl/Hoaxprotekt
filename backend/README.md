# Hoaxprotekt Backend

## Overview

Hoaxprotekt (ScamShield) is a Chrome extension that helps students spot
fraudulent internships, courses and certifications. Messages are analysed
locally in the browser. This folder contains the FastAPI backend.

## Responsibilities

**Available now (Phase 1):** service information, health check and API docs.

**Planned for later phases:** receiving and validating model updates, combining
them with Federated Averaging (FedAvg), and versioning and distributing the
global model. The backend is not meant to receive users' original messages.

## Prerequisites

- Windows with PowerShell
- Python (developed and tested with 3.14)
- Git

## Installation (Windows)

Run these from the repository root.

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

## API endpoints

| Method | Path      | Description                                   |
| ------ | --------- | --------------------------------------------- |
| GET    | `/`       | Application name, welcome message, version, status |
| GET    | `/health` | Health status, application name, version      |

## API documentation

- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc

## Run the tests

From `backend/`, with the virtual environment active:

```powershell
python -m pytest
```

Use `python -m pytest` rather than plain `pytest`, so that Python can find the
`app` package.
