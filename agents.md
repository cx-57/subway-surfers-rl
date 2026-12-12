Fix the current Chromium startup failure and successfully run four independent headless instances of actual Subway Surfers simultaneously.

Use the existing Ape-X infrastructure. Investigate and resolve any startup, memory, inference, capture, or timing bottlenecks encountered.

Test different browser and Python process groupings to determine the fastest stable configuration.

Run a sustained 30-minute test with all four agents contributing valid transitions to the centralized replay buffer.

Report:
- Valid transitions per second, individually and collectively.
- CPU, GPU, RAM, and swap usage.
- Observation latency and timing failures.
- Reset reliability.
- Performance degradation over time.

Do not substitute synthetic environments for actual gameplay. Do not relax timing safeguards to artificially pass tests. If unsuccessful, identify the exact bottleneck.

Keep everything simple. Preserve existing functionality. Main branch only, one commit, files under 500 lines.

Put run artifacts directly in `results/` with short filenames. Use straightforward code and existing tools. Remove dependencies and complexity that serve no clear purpose.
