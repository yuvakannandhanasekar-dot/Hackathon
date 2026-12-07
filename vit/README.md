# MoveSafe — phone-camera movement injury-risk screening

MoveSafe watches a short phone video of a **squat**, a **jump-landing** or **running**. It tracks the body with MediaPipe Pose and measures joint angles. A gating router sends the clip to the biomechanical experts that can see it reliably. The app then returns a risk level, the exact moments that caused it and a short corrective exercise plan.

Qwen3, running locally in Ollama, explains the result in plain language, builds the plan and answers progress questions. It never invents findings: every number comes from the rule-based engine.

> **Screening only — not a diagnosis.** MoveSafe flags movement patterns that published screening tools link to a higher injury risk. It cannot diagnose an injury. If something hurts, see a physiotherapist.

## Run it

Windows, the first run creates the environment:

```
start.bat
```

Any OS:

```
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt      # macOS/Linux: .venv/bin/pip
.venv/Scripts/streamlit run app.py --server.address 0.0.0.0 --server.port 8777
```

(Plain HTTP works on the laptop itself. Phones need HTTPS for the camera: see below.)

The MediaPipe pose models (about 10 MB) download into `models/` on the first analysis.

**Qwen is optional.** Without Ollama, every agent falls back to its deterministic rules and templates, so the app still works fully. To enable Qwen:

```
ollama pull qwen3:4b-instruct
```

The model is chosen in `config.yaml` → `llm.model`. Fallbacks are tried in order: `qwen3:4b`, `qwen3:1.7b`, `qwen3:0.6b`.

### Use it from a phone

`start.bat` serves MoveSafe over **HTTPS**, because phone browsers only allow web pages to use the camera on `https://`. It creates a self-signed certificate with `tools/make_cert.py` and prints the address to open, for example `https://192.168.1.20:8777`.

1. Connect the phone to the same Wi-Fi as the laptop and open that address.
2. The phone warns once that the connection is not private, because the certificate is self-signed. Tap **Advanced → Proceed**. Traffic stays on your Wi-Fi.
3. If Windows asks whether Python may accept connections on private networks, allow it.

**Live coach → This phone's camera** has two modes:
- **Live squat coach.** The phone shows its own camera preview and sends a small frame to the laptop each time the previous one has been processed, about 4–8 frames a second. The laptop runs MediaPipe and the coach, then sends back only the skeleton, rep count and cue, which the phone draws over the preview and speaks aloud. You can switch between the front and back camera.
- **Record and analyse.** After a countdown so you can prop the phone up, it records 4–15 s and sends the clip to the laptop. The clip then goes through the same full analysis as an upload, and only the angles and flags are kept.

On **Analyse**, *Upload video* still opens the phone's camera app or gallery.

Recording tips (the app checks these and tells you what to fix):
- Whole body in frame, feet included, with the phone at hip height about 3 m away.
- Good light. Hold the phone still or prop it up.
- Do 3 or more reps. Squats and landings work best from the **front**. For landing mechanics, squat depth and running, film from the **side**.

### Android app (standalone, fully on the phone)

`android/dist/MoveSafe.apk` (about 58 MB, Android 7+) is the complete app. It runs on its own, offline, with no laptop or Wi-Fi needed. Everything runs on the phone:
- **MediaPipe Pose (WebAssembly).** The lite model is used for the live coach and the full model for analysing clips.
- **The risk engine.** A JavaScript port of the kinematics, capture quality, classifier, router, six experts and noisy-OR coordinator. It reads its thresholds and texts from data exported from the Python code.
- **The coach and the exercise library**, in English, Hindi and Tamil.

The interface is a five-tab app:
- **Home:** the latest result, streak and today's plan with tick-offs.
- **Scan:** record with a countdown and framing check, pick a video, or try a sample clip. Results open with:
  - an animated gauge;
  - replay with skeleton, motion ghosts and flagged moments on the timeline;
  - findings with "show me" jumps;
  - an interactive angle chart synced with the replay;
  - a plan with swaps;
  - an explanation of how the score was decided.
- **Live:** a real-time squat coach with spoken cues, rep count and depth meter.
- **Coach:** an AI assistant.
- **Progress:** trend chart, before/after comparison and history.

History stays on the phone (IndexedDB) and can be exported as JSON.

**AI assistant.** The built-in coach answers instantly and offline. It draws on your results, history, plan and the exercise library, covering terms such as FPPA, LESS and cadence, how to do an exercise, filming tips and pain. Optionally, **Coach → Smarter answers** downloads Qwen3-0.6B (about 400 MB, once) and runs it on the phone with wllama (llama.cpp in WebAssembly). Qwen only rephrases the built-in, grounded answer. Its output goes through the same softening and banned-word checks, and the app falls back to the built-in answer if it fails them. That download is the only time the app uses the internet.

To install: download the APK on the phone, from **How it works → Download the Android app** on the laptop app or by copying it over USB, then allow installs from that source. If an old phone shows *Please update Android System WebView*, update **Android System WebView** and **Chrome** from the Play Store (Chrome 91+ is needed for WebAssembly SIMD).

The web app lives in `mobile/www` and can also be tried in a desktop browser. To rebuild (offline after the first vendor download; needs a JDK and the Android SDK build-tools, no Gradle):

```
.venv/Scripts/python mobile/fetch_vendor.py    # once: MediaPipe, wllama, pose models (checksummed)
.venv/Scripts/python mobile/export_data.py     # thresholds, texts, exercises, sample clips
.venv/Scripts/python android/build_apk.py      # -> android/dist/MoveSafe.apk
.venv/Scripts/python mobile/serve.py           # optional: try it at http://127.0.0.1:8790
```

The APK is signed with the standard Android debug key, which is fine for your own phones. Publishing to the Play Store would need a release key.

**JavaScript ↔ Python parity.** Run `mobile/export_data.py --tests`, then open `http://127.0.0.1:8790/tests.html`. It runs the JS engine on the 10 synthetic clips and compares score, level, flags, occasional findings and cadence with the Python reports. All 10 match.

### IP camera or laptop webcam

**Live coach → IP camera or laptop webcam** reads a webcam or an IP-camera URL (for example the phone app *IP Webcam*) on the laptop.

There is also a desktop version with optional voice:

```
python -m live.live_coach --source 0                         # webcam
python -m live.live_coach --source http://PHONE-IP:8080/video
```

### Interactive results

- **Risk gauge.** The score sits on a green, amber and red dial.
- **Explore tab.** Scrub through the clip frame by frame with a slider, step buttons or "jump to" chips for each rep and finding. The skeleton is redrawn from the landmarks with the live joint angles. An angle chart shows the screening line, shades the flagged reps and marks the current frame; click a point to jump there.
- **Show me frame by frame.** This button on each finding opens the explorer in a dialog at the worst frame.
- **Plan.** Tick off exercises with a daily progress bar, and swap any exercise for another library exercise that targets the same pattern.
- **Live coach.** A depth meter shows how low you are and where a rep counts. The rep counter pops (and the phone vibrates) on every rep, and stopping shows a session summary with the cues you received.

## How it works

```
video ─► Capture-quality gate ─► Pose + kinematics ─► Movement classifier
          (light, blur, shake,     (MediaPipe 33 pts,     (squat / landing / run,
           full body, view)         smoothed angles)        reps & contacts)
                                                               │
                                     Gating router  ◄──────────┘
               eligibility (movement, view) · visibility gate · softmax(log prior + β·quality)
                                          │
     ┌──────────────┬──────────────┬──────┴───────┬──────────────┬──────────────┐
  Knee alignment  Landing mech.  Trunk & hip   Squat technique  Running gait  Symmetry
  (FPPA, knee:    (LESS: knee    (lean, pelvic (heel lift, lean, (overstride,  (L/R
   ankle ratio)    at contact…)   drop, shift)   depth)           cadence…)     diffs)
     └──────────────┴──────────────┴──────┬───────┴──────────────┴──────────────┘
                                          ▼
                    Risk coordinator — 2-of-3-rep consistency, weighted noisy-OR score,
                    LOW / MODERATE / HIGH, confidence, worst moment
                                          │
          ┌───────────────────────────────┼───────────────────────────────┐
   Coach explainer (Qwen)       Exercise planner (Qwen +          Progress Q&A (Qwen +
   validated JSON, softened     tool calls, library IDs only)     DB tools, grounded)
   wording, template fallback   rule-plan fallback                rule fallback
                                          │
                       SQLite history (angles and flags only, never video)
```

| Folder | Contents |
|---|---|
| `agents/` | Perception (`pose_kinematics`, `kinematics`), `capture_quality`, `movement_classifier`, `router`, `experts/`, `risk_coordinator`, Qwen agents (`coach_explainer`, `exercise_planner`, `progress_agent`), `templates` (EN/HI/TA), `annotate`, `synth` (synthetic test clips), `pipeline` |
| `app.py`, `app_pages/`, `ui/` | Streamlit app: Analyse, Live coach, History & progress, How it works |
| `live/` | Real-time squat coach |
| `ui/phone_camera.py` | Browser camera component: live frames to the coach, or a recorded clip to the pipeline |
| `tools/make_cert.py` | Self-signed HTTPS certificate for phone camera access |
| `ui/explore.py` | Frame-by-frame explorer: time scrubber, skeleton view, angle chart with screening line |
| `mobile/` | Standalone phone app: `www/` (JS engine port, pose, live coach, assistant, UI), `export_data.py`, `fetch_vendor.py`, `serve.py` |
| `android/` | Android shell (serves `mobile/www` from a secure in-app origin, TTS, camera, file picker), offline build script and the built APK |
| `storage/` | SQLite sessions and flags (`data/movesafe.db`, or set `MOVESAFE_DB`) |
| `data/exercises.json` | 35 corrective exercises covering all 15 flags |
| `samples/` | Labelled landmark files for building without a camera (`python samples/export_samples.py --all`) |
| `config.yaml` | Every threshold, router prior and model setting |

### Design choices

- **Router as gating.** Each expert declares the movements, views and body parts it needs. An expert is skipped when it can't see what it needs, and the app tells the user how to unlock it (for example "film from the side"). This is MoE-style gating over interpretable rule experts, not a black-box network.
- **Consistency over single frames.** A finding counts only if it appears in at least 2 of 3 reps (per foot for running). One-off findings are listed as "occasional".
- **Weighted noisy-OR score.** risk = 1 − Π(1 − wᵢ·sᵢ). Several moderate findings add up, while one severe finding is enough on its own.
- **Qwen is boxed in.** It receives only structured results and must reply in JSON.
  - The validator drops unknown flags and replaces diagnosis words with template text. Certain-sounding claims are softened to "may increase the risk".
  - The planner may only pick exercise IDs from the library, and its plan is rejected if they don't target the flags.
- **Tamil and Hindi use curated templates.** Small local models produced wrong medical words in those languages; set `llm.qwen_for_tamil_hindi: true` to try Qwen anyway.
- **Heel lift is flagged only in side view.** From the front, heel height is mostly a projection of squat depth.
- **`qwen3:4b-instruct` over `qwen3:4b`.** The `qwen3:4b` build always thinks, which makes it 5–10× slower. Its reasoning is stripped if it is used.
- **WebM (VP8) replay.** The replay is VP8 WebM because it plays in every browser without an H.264 codec install.

## Privacy

Uploaded or phone-recorded video goes to a temporary file that is deleted right after the analysis. Live-coach frames are processed in memory and dropped. Only the angles, flags and scores are stored. Everything, including Qwen, runs on your own machine. The Android app keeps its history on the phone and sends nothing anywhere.

## Tests

```
.venv/Scripts/python -m pytest -q
```

40 tests cover:
- Kinematics, the router and the coordinator.
- The blueprint test matrix T1–T7, on synthetic 3D stick-figure clips with known faults.
- Capture-quality rejections and the exercise-library validator.
- The Qwen agents, with Ollama mocked or absent.
- Storage and progress.
- A full Streamlit `AppTest` run.

## Limitations

- Thresholds come from published 2D screening criteria (LESS, FPPA). They were checked on synthetic clips and rendered mannequin videos, **not yet on a labelled set of real people**: tune `config.yaml` on your own clips.
- 2D video loses depth. Rotation and out-of-plane motion can bias angles, which is why each expert is restricted to the view it is valid in.
- Running analysis expects a side view of a treadmill run or a pass across the frame.
