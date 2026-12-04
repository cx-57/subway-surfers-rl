Extend our existing gameplay recorder to support human demonstrations for imitation learning.

- Integrate keystroke recording into the existing `scripts/gameplay.py`.
- Use pynput on macOS, recording only gameplay arrow keys during explicitly initiated recording sessions.
- Capture original gameplay frames and keypress timestamps using the same monotonic clock.
- Record key presses and releases, distinguishing held keys from repeated actions.
- Preserve episode boundaries and exclude menus, ads, loading screens, and revive screens from training samples.
- Save synchronized recordings and action logs in the existing ignored data directory.
- Support clean termination and ensure recordings are saved correctly.
- Keep recording lightweight. Run YOLO inference and observation extraction offline afterward to maximize capture FPS.
- Verify action-to-frame alignment and report dropped frames.

Do not implement the imitation learning trainer yet.



Do not create unnecessary files or folders. Reuse existing infrastructure, preserve the README, keep Python files under 500 lines, work exclusively on main, and make at most one commit.



Give me the exact terminal command to start recording once implemented.

## Human demonstration recorder

Run from the repository root on macOS:

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/gameplay.py --demonstration --fps 30 --duration 600
```

Select two corners of the gameplay area and confirm with Enter. Return to Chrome
during the countdown. Wait for **Keyboard ready — capturing frames and arrows**.
Recording begins automatically; F9 pauses/ends an episode, F8 resumes a new one,
and Esc or terminal Ctrl+C saves and stops. Use Fn with function keys if macOS
assigns them media controls. Ordinary screenshot mode remains available through
`scripts/gameplay.py` without `--demonstration`.

The recorder uses pynput on macOS and stores only arrow presses, releases and
OS repeat events during active episodes. Frames and events share
`time.monotonic`. Original JPEGs and frame/action/episode JSONL logs are saved
together under ignored `data/raw/demonstrations/session_*`; metadata records capture timing,
missed scheduled slots, and action-to-frame alignment within episode boundaries.
No YOLO inference, observation extraction or imitation-learning trainer runs
during capture. macOS Screen Recording and Accessibility/Input Monitoring
permissions are required for the launching terminal/editor.

Without optional `--config config/rl.local.json` HUD filtering, pause manually
before menus, ads, loading and revive screens. The optional HUD template must
match the selected crop. Chrome focus loss ends the episode; F8 resumes it.
All retained episodes require visual gameplay review before training because
focus/HUD checks cannot certify that every frame is gameplay.

The native listener bypasses keyboard-layout translation for its fixed key set,
avoiding the macOS worker-thread Carbon lookup crash observed in early attempts.
Startup waits for readiness with a timeout and reports failure rather than
announcing successful capture before initialization.

### Retained recordings through December 4, 2026

Six local demonstration sessions contain **26 minutes 11 seconds** of recorded
footage, **23,376 frames**, and **2,659 arrow events**. Durations are rounded.

| Session ID | Duration | Frames | Arrow events | Overlapping presses | Missed capture slots |
| --- | ---: | ---: | ---: | ---: | ---: |
| `1796324960504905000` | 3:59 | 3,571 | 372 | 0 | unavailable |
| `1796329447244036000` | 2:33 | 2,226 | 162 | 0 | unavailable |
| `1796393180067690000` | 5:00 | 4,463 | 518 | 2 | 37 |
| `1796407327781885000` | 5:00 | 4,484 | 506 | 2 | 16 |
| `1796408490816736000` | 5:00 | 4,456 | 588 | 0 | 44 |
| `1796408849222125000` | 4:39 | 4,176 | 513 | 2 | unavailable |

Arrow events include presses and releases. All six session summaries report
frame brackets for every logged action. The newest session was trimmed from the
second death onward. The earlier revive sequence is still present. The total is
retained footage duration. Review gameplay boundaries and overlapping inputs
before using the sessions for training.

Captures remain local in ignored data folders. See [offline review](docs/offline.md).
