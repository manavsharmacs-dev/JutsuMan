# Gesture Control

Control your computer with hand gestures through your webcam.

## Setup (Mac)

```bash
cd gesture-control
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

The first run downloads the hand-gesture model (~8 MB) into `models/`.

### Permissions (one time)
macOS will ask for these the first time; if it doesn't, add them manually in
**System Settings > Privacy & Security**:
- **Camera**: your terminal app (Terminal, iTerm, or VS Code)
- **Accessibility**: the same app, so it can press keyboard shortcuts

Restart the terminal after granting them.

## Default gestures

| Gesture | Action |
|---|---|
| 👍 Thumb up | Open Google |
| 👎 Thumb down | Close current tab (Cmd+W) |
| ☝️ Pointing up | New tab (Cmd+T) |
| 🤟 I-love-you sign | Open YouTube |
| ✋ Open palm | Pause / resume all gestures |

Hold a gesture for about half a second. The cyan bar in the preview fills up, then the action fires once.

Change mappings or timing in `config.yaml`. No code changes needed.

## Files
- `main.py`: webcam loop and preview window
- `tracker.py`: MediaPipe gesture recognition
- `gestures.py`: hold-to-fire and cooldown logic
- `actions.py`: what each action type does
- `config.yaml`: your gesture → action mappings
