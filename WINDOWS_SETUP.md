# Running Mira on Windows

## 1. Install once
- **Python 3.11** from https://www.python.org/downloads/ (tick **"Add python.exe to PATH"** in the installer).
- **Node.js 20 LTS or newer** from https://nodejs.org/
- **Google Chrome** (the microphone works there).

Check in a new PowerShell window:
```powershell
py -3.11 --version
node --version
```

## 2. Unzip
Unzip to a short path with no spaces, for example `C:\AI_Healthcare_Agent`.
The folder must contain `backend`, `frontend`, `data` and the `.env` file (your API keys).

## 3. Backend setup (one time, ~5–10 min, downloads ~1 GB)
```powershell
cd C:\AI_Healthcare_Agent
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

## 4. Frontend setup (one time)
```powershell
cd C:\AI_Healthcare_Agent\frontend
npm install
```

## 5. Run (every time) — two PowerShell windows

**Window 1 – backend**
```powershell
cd C:\AI_Healthcare_Agent\backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Wait for `Application startup complete`.

**Window 2 – frontend**
```powershell
cd C:\AI_Healthcare_Agent\frontend
npm run dev
```

Open **http://localhost:3000** in Chrome → **Talk to Mira** → allow the microphone.

Stop either one with `Ctrl + C`.

## Checks / problems
| Problem | Fix |
|---|---|
| `py` not found | Reinstall Python and tick "Add to PATH", or use `python` instead of `py -3.11` |
| `npm` blocked: "running scripts is disabled" | Run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or use `npm.cmd install` / `npm.cmd run dev` |
| Windows Firewall pop-up for Python/Node | Click **Allow** (private networks) |
| Port 8000 or 3000 already in use | Close the other program, or restart the PC |
| Page loads but Mira doesn't answer | Backend window must be running; open http://localhost:8000/api/voice/config — it should show `"assistant_ready":true` |
| Microphone blocked | Chrome address bar → lock icon → Microphone → Allow, then reload |

Run the tests (optional):
```powershell
cd C:\AI_Healthcare_Agent\backend
..\.venv\Scripts\python.exe -m pip install -r ..\requirements-dev.txt
..\.venv\Scripts\python.exe -m pytest -q
```

Settings such as the agent name, hospital name, doctor phone and API keys are in the `.env` file
(open with Notepad). Restart the backend after changing it.
