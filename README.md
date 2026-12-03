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
together under ignored `data/raw/session_*`; metadata records capture timing,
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

### Verified recording — December 3, 2026

Local session `data/raw/session_1796324370339297000` completed successfully:

| Check | Result |
| --- | --- |
| Saved original frames | 450; all referenced image files exist |
| Duration / effective FPS | 30.005 seconds / approximately 15 FPS |
| Requested FPS / missed scheduled slots | 30 FPS / 450 missed slots |
| Arrow events | 101: 51 presses and 50 releases |
| Press counts | Up 26, down 9, left 8, right 8 |
| Press/release consistency | No invalid sequences; up held at session end, explicitly canceled at boundary |
| Maximum action-to-frame bracket | 71.1 ms |
| Maximum frame gap | 71.3 ms |
| Unbracketed events | One final left release has no following frame |

Six sampled images throughout the recording show gameplay. This is a sampled
visual check, not exhaustive episode approval. Logged events are internally
consistent; completeness against every physical keypress cannot be proved
without a separate reference. Effective capture speed was approximately half
the requested rate, so use measured timestamps rather than assuming 30 FPS.

Verification: 294 regression tests ran successfully, one skipped, including
arrow decoding, repeat/release handling, startup readiness and episode-scoped
alignment. A native macOS input/capture smoke test also saved arrow events and
frames. Captures remain local in ignored data folders. Details and offline
review guidance are in [docs/offline.md](docs/offline.md).
