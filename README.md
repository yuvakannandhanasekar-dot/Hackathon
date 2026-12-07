# Hackathon
Hackathons models and Applications

## Projects

| Project | What it does | Run |
|---|---|---|
| [FloodGuard AI](floodguard-ai/) | Flood-risk monitoring and relief operations: an explainable 0–100 flood-risk score from live rain, soil and river data, a per-river machine-learning forecast, flood zones and relief camps with supply tracking, a public SOS page with a nearest-camp finder, an SOS triage queue for coordinators, and area emergency alerts (Telegram, email, SMS). English, Hindi and Tamil. | `pip install flask waitress` then `python "floodguard-ai/Flood guard.py"` and open http://localhost:8077 |
| [MoveSafe](vit/) | Phone-camera injury-risk screening for squats, jump-landings and running: MediaPipe pose tracking, a gating router over six biomechanical experts, a risk coordinator with LOW/MODERATE/HIGH scoring and the worst moment highlighted, plus local Qwen3 (Ollama) agents that explain results, build a validated corrective exercise plan and answer progress questions. Live coach and record-and-analyse straight from the phone's camera (HTTPS), history and progress charts, printable report. English, Hindi and Tamil; video is never stored. | `vit\start.bat` (or `pip install -r vit/requirements.txt` then `streamlit run vit/app.py`) and open the printed https:// address (port 8777) |
