"""Configure Chrome lifecycle, train DQN, or compare it with uniform random actions."""

import argparse
import json
import math
from pathlib import Path
import platform
import sys
from time import time_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
from agent.capture import ScreenSource, select_region
from agent.detection import DEFAULT_OBSTACLE_CHECKPOINT
from scripts.gameplay import countdown, select_area


def prompt_capture(message, delay):
    input(message + "\nPress Enter here, then switch to Chrome. ")
    countdown(delay)


def select_point(image, label="START button position"):
    title = f"Click the {label} | Enter: confirm | Esc: cancel"
    point = []

    def mouse(event, x, y, flags, data):
        if event == cv2.EVENT_LBUTTONDOWN:
            point[:] = [x, y]

    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title, mouse)
    try:
        while True:
            preview = image.copy()
            if point:
                cv2.circle(preview, tuple(point), 8, (0, 255, 0), 2)
            cv2.imshow(title, preview)
            key = cv2.waitKey(20) & 0xFF
            if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                raise RuntimeError("Setup cancelled")
            if key in (10, 13) and point:
                return point
    finally:
        cv2.destroyAllWindows()


def configure_ui(config, path, source, delay, start_image=None):
    from agent.capture import GameOverDetector

    if start_image is None:
        prompt_capture("Reload manually and leave Chrome on the initial START menu after any ad ends.", delay)
        start_image = source().image
        start_x, start_y = select_point(start_image)
        for command in config["reset_commands"]:
            if command["type"] == "click":
                command["x"] = start_x / start_image.shape[1]
                command["y"] = start_y / start_image.shape[0]
                break
    print("Select a static START-menu-only label (such as PRESS TO PLAY), then Enter.", flush=True)
    start_patch = select_area(start_image)
    if start_patch is None:
        raise RuntimeError("UI calibration cancelled")
    prompt_capture("Start a run and keep playing during the countdown. Capture must show ACTIVE gameplay.", delay)
    game_image = source().image
    print("Select a small static gameplay-only HUD icon, such as PAUSE. Exclude changing numbers.", flush=True)
    gameplay_patch = select_area(game_image)
    if gameplay_patch is None:
        raise RuntimeError("UI calibration cancelled")
    specs = []
    for name, image, rectangle, other in (
        ("start_ui", start_image, start_patch, game_image),
        ("gameplay_ui", game_image, gameplay_patch, start_image),
    ):
        x, y, width, height = rectangle
        h, w = image.shape[:2]
        roi = [x / w, y / h, (x + width) / w, (y + height) / h]
        template = image[y:y + height, x:x + width]
        detector = GameOverDetector(template, roi)
        _, score = detector.update(other, 0.0)
        if score >= detector.threshold:
            raise ValueError(f"{name} marker matches both menu and gameplay; select a more distinctive icon")
        template_path = path.with_suffix(f".{name}.png")
        specs.append((name, template_path, template, roi))
    for name, template_path, template, roi in specs:
        if not cv2.imwrite(str(template_path), template):
            raise OSError("Could not save UI template")
        config[name] = dict(template=template_path.name, roi=roi, threshold=0.94)
    config["reset_timeout"] = max(90.0, config.get("reset_timeout", 0))


def calibrate_ui(args):
    path = args.config.resolve()
    config = json.loads(path.read_text())
    source = ScreenSource(config["region"])
    try:
        configure_ui(config, path, source, args.countdown)
        path.write_text(json.dumps(config, indent=2) + "\n")
        print(f"Updated UI calibration in {path}. Run check again.")
    finally:
        source.close()


def setup(args):
    from agent.capture import GameOverDetector

    path = args.config.resolve()
    template_path = path.with_suffix(".game_over.png")
    if path.exists() or template_path.exists():
        raise ValueError("Setup output already exists; use a new --config filename")
    prompt_capture("Show the complete gameplay area in Chrome.", args.countdown)
    region = select_region(args.monitor)
    if region is None:
        return
    source = ScreenSource(region)
    try:
        prompt_capture("Play until the revive screen is visible. Leave it open and "
                       "keep the browser position and zoom fixed.", args.countdown)
        image = source().image
        print("Select a fixed label on the revive screen, such as its title. "
              "Click two opposite corners, then Enter.", flush=True)
        patch = select_area(image)
        if patch is None:
            return
        x, y, width, height = patch
        height_image, width_image = image.shape[:2]
        roi = [x / width_image, y / height_image,
               (x + width) / width_image, (y + height) / height_image]
        template = image[y:y + height, x:x + width]
        terminal_detector = GameOverDetector(template, roi)
        skip_x, skip_y = select_point(image, "corner that dismisses revive")
        prompt_capture("Click that corner in Chrome to dismiss revive. "
                       "Leave the resulting menu visible without starting a run.", args.countdown)
        start_image = source().image
        _, menu_score = terminal_detector.update(start_image, 0.0)
        if menu_score >= terminal_detector.threshold:
            raise ValueError("Game-over patch also matches the start menu; choose a distinctive death-only label")
        start_x, start_y = select_point(start_image)
        config = dict(
            region=region,
            game_over=dict(template=template_path.name, roi=roi, threshold=0.94),
            revive_dismiss=dict(type="click", x=skip_x / width_image, y=skip_y / height_image),
            reset_commands=[
                dict(type="hotkey", keys=["command" if platform.system() == "Darwin" else "ctrl", "r"]),
                dict(type="wait", seconds=5.0),
                dict(type="click", x=start_x / width_image, y=start_y / height_image),
                dict(type="wait", seconds=0.5),
            ],
            reset_timeout=90.0, freeze_seconds=5.0, freeze_timeout_seconds=60.0,
            motion_threshold=0.005,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        configure_ui(config, path, source, args.countdown, start_image=start_image)
        if not cv2.imwrite(str(template_path), template):
            raise OSError("Could not save game-over template")
        path.write_text(json.dumps(config, indent=2) + "\n")
        print(f"Saved {path}. Run the check command before training.")
    finally:
        source.close()


def calibrate_opening(args):
    path = args.config.resolve()
    config = json.loads(path.read_text())
    source = ScreenSource(config["region"])
    try:
        prompt_capture("Leave Chrome on PRESS TO PLAY.", args.countdown)
        image = source().image
    finally:
        source.close()
    print("Select the fixed MyTour logo with two clicks, then press Enter.", flush=True)
    patch = select_area(image)
    if patch is None:
        return
    x, y, width, height = patch
    h, w = image.shape[:2]
    click_x, click_y = select_point(image, "PRESS TO PLAY text")
    template = path.with_suffix(".opening_ui.png")
    if not cv2.imwrite(str(template), image[y:y + height, x:x + width]):
        raise OSError("Could not save opening screen marker")
    config["opening_ui"] = dict(
        template=template.name, roi=[x / w, y / h, (x + width) / w, (y + height) / h],
        click=dict(x=click_x / w, y=click_y / h),
    )
    path.write_text(json.dumps(config, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("setup", "calibrate-ui", "calibrate-opening", "check",
                                         "train", "evaluate", "probe", "benchmark"))
    parser.add_argument("--game-url", default="https://poki.com/en/g/subway-surfers")
    parser.add_argument("--backend", choices=("desktop", "headless"),
                        help="Playwright by default, desktop for calibration or legacy control")
    parser.add_argument("--headed", action="store_true",
                        help="Show each Playwright agent in its own Chromium window")
    parser.add_argument("--browser-channel", choices=("chromium", "shell", "chrome"), default="chromium")
    parser.add_argument("--browser-storage-state", type=Path,
                        help="Playwright storage-state JSON to copy into each fresh actor context")
    parser.add_argument("--viewport", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--fullscreen-button", default="Fullscreen",
                        help="Accessible name of the game's fullscreen button (empty to skip)")
    parser.add_argument("--complete-tutorial", action=argparse.BooleanOptionalAction, default=None,
                        help="Follow first-run tutorial prompts (default for calibrated headless runs except benchmark)")
    parser.add_argument("--load-seconds", type=float, default=15.0)
    parser.add_argument("--probe-seconds", type=float, default=5.0)
    parser.add_argument("--canvas-url", help="URL substring identifying the inspected game iframe")
    parser.add_argument("--capture-method", choices=("page", "canvas", "cdp", "cdp-jpeg"))
    parser.add_argument("--probe-click", type=float, nargs=2, action="append", metavar=("X", "Y"),
                        help="Explicit inspected canvas point to click, normalized to [0, 1)")
    parser.add_argument("--probe-actions", action="store_true", help="Probe all four page-local arrow keys")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--checkpoint", type=Path,
                        default=DEFAULT_OBSTACLE_CHECKPOINT)
    parser.add_argument("--model", type=Path, help="DQN model for evaluation or training resume")
    parser.add_argument("--replay", type=Path, help="Replay buffer to restore with --model")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-save", action="store_true", help="Train in memory with terminal output only")
    parser.add_argument("--no-video", action="store_true", help="Skip saving gameplay videos over 20 seconds")
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--duration-seconds", type=float,
                        help="Ape-X measurement window after every actor has contributed; steps is a safety cap")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--contexts-per-browser", type=int, default=1,
                        help="Headless actors sharing each Chromium process (default: one)")
    parser.add_argument("--actors-per-process", type=int, default=1,
                        help="Headless Ape-X actors per Python process (default: one)")
    parser.add_argument("--timing-retries", type=int, default=0,
                        help="Ape-X retries for consecutive timing failures (default: zero)")
    parser.add_argument("--algorithm", choices=("dqn", "apex"), default="dqn")
    parser.add_argument("--headed-workers", type=int,
                        help="Number of visible Ape-X browsers (default: 1); with --workers 2, "
                             "use 0 for both headless, 1 for mixed, or 2 for both visible")
    parser.add_argument("--policy", action="append", help="Headless evaluation policy: noop, random, or dqn=PATH")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--learning-starts", type=int, default=500)
    parser.add_argument("--buffer-size", type=int, default=20_000)
    parser.add_argument("--action-seconds", type=float, default=0.12)
    parser.add_argument("--jump-roll-penalty", type=float, default=0.0,
                        help="Subtract this much reward per jump or roll during training")
    parser.add_argument("--episode-seconds", type=float, default=120.0)
    parser.add_argument("--countdown", type=int, default=5)
    parser.add_argument("--monitor", type=int, default=1)
    args = parser.parse_args()
    if not math.isfinite(args.jump_roll_penalty) or args.jump_roll_penalty < 0:
        parser.error("--jump-roll-penalty must be finite and nonnegative")
    if args.jump_roll_penalty and args.mode != "train":
        parser.error("--jump-roll-penalty requires train mode")
    apex = args.algorithm == "apex"
    args.capture_method = args.capture_method or ("cdp-jpeg" if apex else "page")
    calibration = args.mode in ("setup", "calibrate-ui", "calibrate-opening")
    args.backend = args.backend or ("desktop" if calibration else "headless")
    if args.browser_storage_state is not None:
        if args.backend != "headless" or calibration or args.mode == "probe":
            parser.error("--browser-storage-state requires a Playwright gameplay mode")
        if not args.browser_storage_state.is_file():
            parser.error("--browser-storage-state must be an existing JSON file")
    if args.duration_seconds is not None and (
            not apex or not math.isfinite(args.duration_seconds) or args.duration_seconds <= 0):
        parser.error("--duration-seconds must be positive and finite and requires Ape-X training")
    if args.contexts_per_browser < 1:
        parser.error("--contexts-per-browser must be positive")
    if args.actors_per_process < 1 or (not apex and args.actors_per_process > 1):
        parser.error("--actors-per-process must be positive and grouping requires Ape-X training")
    if args.timing_retries < 0 or (not apex and args.timing_retries):
        parser.error("--timing-retries must be nonnegative and is supported only by Ape-X training")
    if args.contexts_per_browser > 1 and (
            args.backend != "headless" or args.headed
            or (not apex and args.mode not in {"benchmark", "evaluate"})):
        parser.error("--contexts-per-browser requires headless evaluate, benchmark, or Ape-X training")
    if apex:
        if args.mode != "train" or args.backend != "headless":
            parser.error("apex requires train with the Playwright backend")
        if args.headed or args.policy:
            parser.error("Ape-X uses --headed-workers and assigns its own actor policies")
        args.headed_workers = 1 if args.headed_workers is None else args.headed_workers
        if not 0 <= args.headed_workers <= args.workers <= args.steps or args.workers < 1:
            parser.error("Require 0 <= headed workers <= workers <= steps and at least one worker")
        if args.headed_workers and args.browser_channel == "shell":
            parser.error("Visible actors require chromium or chrome")
    elif args.headed_workers is not None:
        parser.error("--headed-workers requires --algorithm apex")
    if args.headed and (args.backend == "desktop" or args.browser_channel == "shell"):
        parser.error("--headed requires the Playwright backend with chromium or chrome")
    args.config = args.config or Path(
        "config/rl.headless.json" if args.backend == "headless" else "config/rl.local.json")
    if args.no_save and (args.mode != "train" or args.output is not None):
        parser.error("--no-save is for train and cannot be combined with --output")
    if args.countdown < 0 or args.episodes < 1 or args.steps < 1:
        parser.error("Countdown must be nonnegative; episodes/steps must be positive")
    if (args.backend == "headless" and not calibration) or args.mode == "probe":
        from agent.rl.probe import validate_game_url

        try:
            validate_game_url(args.game_url)
        except ValueError as error:
            parser.error(str(error))
    if args.mode == "probe":
        from agent.rl.probe import probe

        args.viewport = args.viewport or [1428, 822]
        print(json.dumps(probe(args), indent=2))
        return
    if args.backend == "headless" and calibration:
        parser.error("Desktop calibration commands require --backend desktop")
    if args.mode == "setup":
        setup(args)
        return
    if args.mode == "calibrate-ui":
        calibrate_ui(args)
        return
    if args.mode == "calibrate-opening":
        calibrate_opening(args)
        return
    parallel = args.backend == "headless" and args.mode in ("evaluate", "benchmark")
    if args.mode == "benchmark" and not parallel:
        parser.error("benchmark requires --backend headless")
    if not (parallel or apex) and (args.workers != 1 or args.policy):
        parser.error("--workers applies to Playwright evaluate, benchmark, or Ape-X training")
    if args.policy and args.model:
        parser.error("Use either --model or repeated --policy assignments")
    if args.mode == "evaluate" and args.model is None and not parallel:
        parser.error("evaluate requires --model")
    if args.replay is not None and args.model is None:
        parser.error("--replay requires --model")
    if args.replay is not None and args.mode != "train":
        parser.error("--replay is only supported in train mode")
    from stable_baselines3.common.monitor import Monitor
    from agent.rl.chrome import ChromeBackend, load_config
    from agent.rl.env import SubwayEnv
    from agent.rl.learning import evaluate, load_model, train

    config = load_config(args.config)
    if args.jump_roll_penalty:
        config["jump_roll_penalty"] = args.jump_roll_penalty
    args.video_dir = None
    if args.backend == "headless":
        if args.capture_method == "canvas":
            parser.error("Headless gameplay supports page, cdp and cdp-jpeg capture")
        args.viewport = args.viewport or [1428, 886]
        args.canvas_url = args.canvas_url or ".gdn.poki.com/"
        if args.complete_tutorial is None:
            args.complete_tutorial = args.mode != "benchmark" and bool(config.get("tutorial"))
        if (args.mode in {"train", "evaluate"} and not args.no_save
                and not args.no_video and args.duration_seconds is None):
            args.video_dir = Path("results")
    output = args.output or Path("models/rl") / f"{args.mode}_{time_ns()}"
    if args.no_save:
        output = None
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    if apex:
        from agent.rl.apex import train_apex

        train_apex(args, config, output)
        return
    if parallel:
        from agent.rl.parallel import evaluate_headless

        evaluate_headless(args, output)
        return
    if args.backend == "headless":
        from agent.rl.headless import HeadlessBackend

        backend = HeadlessBackend(config, args.checkpoint, args)
    else:
        backend = ChromeBackend(config, args.checkpoint)
    env = Monitor(SubwayEnv(backend, action_seconds=args.action_seconds,
                            max_episode_seconds=args.episode_seconds,
                            jump_roll_penalty=args.jump_roll_penalty),
                  str(output / "episodes") if output is not None else None)
    try:
        # Model load happens before binding controls to the foreground Chrome window.
        model = load_model(args.model) if args.mode == "evaluate" else None
        destination = str(output) if output is not None else "terminal only"
        if args.backend == "desktop":
            print(f"AUTOMATED CONTROL: focus the selected Chrome window. Output: {destination}", flush=True)
            print("Switching away stops controls. PyAutoGUI's top-left mouse failsafe is enabled.", flush=True)
            countdown(args.countdown)
        else:
            mode = "HEADED" if args.headed else "HEADLESS"
            print(f"{mode} CHROMIUM. Output: {destination}", flush=True)
        if args.mode == "check":
            # Observe a complete no-op episode to test death recognition and resetting twice.
            for episode in range(2):
                _, info = env.reset(seed=args.seed)
                while True:
                    _, _, terminated, truncated, info = env.step(0)
                    if terminated or truncated:
                        print(json.dumps(info, indent=2), flush=True)
                        if truncated:
                            raise RuntimeError("No game-over detected before time limit; review template/reset setup")
                        break
            print("Two game-over detections and resets completed.")
        elif args.mode == "train":
            train(env, output, steps=args.steps, seed=args.seed,
                  checkpoint_every=args.checkpoint_every, learning_starts=args.learning_starts,
                  buffer_size=args.buffer_size, resume=args.model, replay=args.replay)
        else:
            print(json.dumps(evaluate(env, model, output, args.episodes, args.seed), indent=2))
    except Exception:
        if args.backend == "headless" and output is not None:
            backend.source.save_failure(output / "failure.png")
        raise
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("RL run stopped.")
        raise SystemExit(130) from None
    except ModuleNotFoundError as exc:
        if exc.name == "playwright":
            raise SystemExit("Headless probe requires: pip install playwright; python -m playwright install chromium") from None
        if exc.name not in {"stable_baselines3", "gymnasium", "pyautogui", "AppKit"}:
            raise
        raise SystemExit(
            f"Missing RL dependency: {exc.name}. "
            f"Run {sys.executable!r} -m pip install -r requirements.txt"
        ) from None
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"RL failed: {exc}")
