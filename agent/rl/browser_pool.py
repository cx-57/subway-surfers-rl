"""Own shared headless Chromium servers while actor clients own their contexts."""
from contextlib import contextmanager
from importlib.resources import files
import json
import os
from queue import Empty, Queue
import subprocess
import sys
from threading import Thread
from urllib.parse import urlsplit

from .probe import chromium_options


# Use the Node package shipped with Python Playwright so both ends match.
_SERVER = """
const { chromium } = require(process.argv[1]);
const options = JSON.parse(process.argv[2]);
(async () => {
    const server = await chromium.launchServer({ ...options, host: '127.0.0.1', port: 0 });
    server.on('close', () => process.exit(0));
    process.stdin.resume();
    process.stdin.once('end', () => server.close().catch(error => {
        console.error(error.message);
        process.exit(1);
    }));
    if (process.stdin.readableEnded) {
        await server.close();
    } else {
        console.log(JSON.stringify({ endpoint: server.wsEndpoint() }));
    }
})().catch(error => {
    process.stdout.write(JSON.stringify({ error: error.message }) + '\\n', () => process.exit(1));
});
"""


@contextmanager
def browser_server(args, startup_seconds=25):
    driver = files("playwright").joinpath("driver")
    node = os.environ.get("PLAYWRIGHT_NODEJS_PATH") or str(
        driver.joinpath("node.exe" if os.name == "nt" else "node"))
    options = chromium_options(args, int(startup_seconds * 1000))
    options["headless"] = True
    process = subprocess.Popen(
        [node, "-e", _SERVER, str(driver.joinpath("package")), json.dumps(options)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    reply = Queue(maxsize=1)
    reader = Thread(target=lambda: reply.put(process.stdout.readline().strip()), daemon=True)
    reader.start()
    try:
        try:
            line = reply.get(timeout=startup_seconds + 2)
        except Empty:
            raise RuntimeError("Shared Chromium server did not report its endpoint") from None
        try:
            result = json.loads(line)
        except ValueError:
            raise RuntimeError("Shared Chromium server exited without a startup report") from None
        if not isinstance(result, dict):
            raise RuntimeError("Shared Chromium server returned an invalid startup report")
        if result.get("error"):
            error = result["error"].splitlines()[0]
            if "Executable doesn't exist" in error and args.browser_channel != "chrome":
                error += f". Install it with: {sys.executable} -m playwright install chromium"
            raise RuntimeError(f"Shared Chromium startup failed: {error}")
        endpoint = result.get("endpoint", "")
        url = urlsplit(endpoint)
        if url.scheme != "ws" or url.hostname != "127.0.0.1" or not url.port:
            raise RuntimeError("Shared Chromium server failed to start on loopback")
        yield endpoint
    finally:
        process.stdin.close()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        reader.join(timeout=1)
        process.stdout.close()


def browser_endpoints(stack, args, headed_actors):
    """Assign groups by actor index and leave singletons on the original path."""
    endpoints = [None] * len(headed_actors)
    group_size = getattr(args, "contexts_per_browser", 1)
    if group_size <= 1:
        return endpoints
    headless = [index for index, headed in enumerate(headed_actors) if not headed]
    for start in range(0, len(headless), group_size):
        group = headless[start:start + group_size]
        if len(group) > 1:
            endpoint = stack.enter_context(browser_server(args))
            for index in group:
                endpoints[index] = endpoint
    return endpoints


def browser_count(endpoints):
    return sum(endpoint is None for endpoint in endpoints) + len({e for e in endpoints if e})
