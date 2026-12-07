/** Profile validated transitions from a caller-supplied Node runtime. */
import assert from 'node:assert/strict';
import { fork } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { verifyRuntime } from './check_standalone_runtime.mjs';
import { advance, isEntrypoint, loadRuntimeFactory, snapshot, withRuntimes } from './standalone_runtime.mjs';

const defaultCounts = [1, 2, 4, 8, 16, 32, 64, 128, 256];
const mib = 1024 ** 2;

class BenchmarkLimit extends Error {}

async function runStage(createRuntime, count, options) {
    const initialRss = process.memoryUsage.rss();
    const startup = performance.now();
    const cpu = process.cpuUsage();
    let peakRss = initialRss;
    let lastRssSample = -Infinity;
    let measuredAt = null;
    let measuredUntil = null;
    let measuredCpu = null;
    let measuredCpuAt = null;
    let readyAt = null;
    let validTransitions = 0;
    let terminalTransitions = 0;
    let simulationMilliseconds = 0;
    let measuredResets = 0;
    let measuredResetMilliseconds = 0;
    let stopReason = null;
    let status = 'completed';

    function checkLimits(sample = false) {
        const now = performance.now();
        if (sample || now - lastRssSample >= 25) {
            peakRss = Math.max(peakRss, process.memoryUsage.rss());
            lastRssSample = now;
        }
        if (peakRss > options.maxRssMiB * mib) {
            throw new BenchmarkLimit(`RSS limit exceeded (${options.maxRssMiB} MiB)`);
        }
        if (now - startup >= options.maxWallSeconds * 1000) {
            throw new BenchmarkLimit(`wall time limit reached (${options.maxWallSeconds} s)`);
        }
    }

    async function reset(actor, seed) {
        await actor.runtime.reset(seed);
        await snapshot(actor.runtime, 0, `environment ${actor.index} after reset`);
        actor.milliseconds = 0;
        actor.terminated = false;
    }

    async function runTicks(actors, ticks, measured) {
        async function tick(actor, index) {
            checkLimits();
            if (actor.terminated) {
                const before = performance.now();
                await reset(actor, options.seed + actor.index + count * ++actor.episode);
                if (measured) {
                    measuredResets++;
                    measuredResetMilliseconds += performance.now() - before;
                }
            }
            const action = (index + actor.index) % 5;
            const transition = await advance(actor.runtime, action, options.durationMilliseconds,
                actor.milliseconds, `environment ${actor.index} at step ${index}`);
            actor.terminated = transition.terminated;
            actor.milliseconds = transition.milliseconds;
            if (measured) {
                validTransitions++;
                terminalTransitions += Number(transition.terminated);
                simulationMilliseconds += transition.elapsedMilliseconds;
            }
        }

        for (let index = 0; index < ticks; index++) {
            if (options.mode === 'serial') {
                for (const actor of actors) await tick(actor, index);
            } else {
                const outcomes = await Promise.allSettled(actors.map(actor => tick(actor, index)));
                // Let the wave finish before closing any runtimes.
                const failure = outcomes.find(outcome => outcome.status === 'rejected');
                if (failure) throw failure.reason;
            }
        }
    }

    try {
        await withRuntimes(createRuntime, async open => {
            checkLimits(true);
            const actors = [];
            for (let index = 0; index < count; index++) {
                const actor = { index, runtime: await open(), episode: 0 };
                await reset(actor, options.seed + index);
                actors.push(actor);
                checkLimits(true);
            }
            readyAt = performance.now();
            await runTicks(actors, options.warmupSteps, false);
            if (options.warmupSteps) {
                for (const actor of actors) {
                    actor.episode = 0;
                    await reset(actor, options.seed + actor.index);
                    checkLimits();
                }
            }
            measuredAt = performance.now();
            measuredCpuAt = process.cpuUsage();
            try {
                await runTicks(actors, options.stepsPerEnvironment, true);
                checkLimits(true);
            } finally {
                measuredUntil = performance.now();
                measuredCpu = process.cpuUsage(measuredCpuAt);
            }
        });
    } catch (error) {
        status = error instanceof BenchmarkLimit ? 'stopped' : 'failed';
        stopReason = error instanceof AggregateError
            ? [error.message, ...error.errors.map(reason => reason?.message ?? String(reason))].join(': ')
            : error?.message ?? String(error);
    }
    const totalCpu = process.cpuUsage(cpu);
    const measuredSeconds = measuredAt === null ? null : (measuredUntil - measuredAt) / 1000;
    return {
        environments: count,
        status,
        stopReason,
        requestedTransitions: count * options.stepsPerEnvironment,
        validTransitions,
        terminalTransitions,
        simulationMilliseconds,
        startupSeconds: readyAt === null ? null : (readyAt - startup) / 1000,
        elapsedSeconds: (performance.now() - startup) / 1000,
        measuredSeconds,
        validTransitionsPerSecond: measuredSeconds ? validTransitions / measuredSeconds : null,
        simulatedSecondsPerSecond: measuredSeconds ? simulationMilliseconds / 1000 / measuredSeconds : null,
        measuredResets,
        meanMeasuredResetMilliseconds: measuredResets ? measuredResetMilliseconds / measuredResets : null,
        totalCpuSeconds: (totalCpu.user + totalCpu.system) / 1e6,
        measuredCpuPercent: measuredSeconds ? (measuredCpu.user + measuredCpu.system) / 1e4 / measuredSeconds : null,
        initialRssMiB: initialRss / mib,
        peakSampledRssMiB: peakRss / mib,
        incrementalRssMiBPerEnvironment: (peakRss - initialRss) / mib / count,
    };
}

function benchmarkSettings(options) {
    const settings = {
        counts: defaultCounts,
        stepsPerEnvironment: 1000,
        warmupSteps: 100,
        durationMilliseconds: 16,
        mode: 'serial',
        maxWallSeconds: 30,
        maxRssMiB: 1024,
        seed: 17,
        ...options,
    };
    assert.ok(Array.isArray(settings.counts) && settings.counts.length
        && settings.counts.every((count, index, all) =>
            Number.isSafeInteger(count) && count > 0 && (!index || count > all[index - 1])),
    'environment counts must be positive, unique and increasing');
    for (const key of ['stepsPerEnvironment', 'durationMilliseconds', 'warmupSteps', 'seed']) {
        assert.ok(Number.isSafeInteger(settings[key])
            && settings[key] >= (['warmupSteps', 'seed'].includes(key) ? 0 : 1),
        `invalid ${key}`);
    }
    for (const key of ['maxWallSeconds', 'maxRssMiB']) {
        assert.ok(Number.isFinite(settings[key]) && settings[key] > 0, `invalid ${key}`);
    }
    assert.ok(['serial', 'concurrent'].includes(settings.mode), 'mode must be serial or concurrent');
    const largestCount = settings.counts.at(-1);
    assert.ok(Number.isSafeInteger(settings.seed + largestCount
        * (settings.stepsPerEnvironment + settings.warmupSteps + 1)), 'benchmark seed range exceeds safe integers');
    return settings;
}

async function runLadder(settings, runOne) {
    const runs = [];
    for (const count of settings.counts) {
        const run = await runOne(count);
        const baseline = runs[0] ?? run;
        if (run.status === 'completed') {
            run.scalingEfficiency = run.validTransitionsPerSecond
                / baseline.validTransitionsPerSecond * baseline.environments / count;
        }
        runs.push(run);
        if (run.status !== 'completed') break;
    }
    return { settings, runs, stopReason: runs.at(-1).stopReason };
}

export async function benchmarkLadder(createRuntime, options = {}) {
    const settings = benchmarkSettings(options);
    return runLadder(settings, count => runStage(createRuntime, count, settings));
}

function runChild(job, timeoutMilliseconds) {
    return new Promise((resolveJob, rejectJob) => {
        const child = fork(fileURLToPath(import.meta.url), ['--internal-stage'], {
            execArgv: [],
            stdio: ['ignore', 'ignore', 'inherit', 'ipc'],
        });
        let response;
        let timedOut = false;
        const deadline = setTimeout(() => {
            timedOut = true;
            child.kill('SIGKILL');
        }, Math.min(timeoutMilliseconds, 2 ** 31 - 1));
        child.once('message', message => { response = message; });
        child.once('error', error => {
            clearTimeout(deadline);
            rejectJob(error);
        });
        child.once('close', (code, signal) => {
            clearTimeout(deadline);
            if (timedOut) rejectJob(new BenchmarkLimit('subprocess watchdog stopped an unresponsive runtime'));
            else if (response?.ok && code === 0) resolveJob(response.result);
            else rejectJob(new Error(response?.error ?? `benchmark subprocess exited (${signal ?? code})`));
        });
        child.send(job, error => {
            if (error && !timedOut) {
                child.kill();
                rejectJob(error);
            }
        });
    });
}

export async function benchmarkModule(modulePath, options = {}) {
    const settings = benchmarkSettings(options);
    // The stage limit covers runtime work; allow one second for process startup and cleanup.
    const deadline = settings.maxWallSeconds * 1000 + 1000;
    let preflight;
    try {
        preflight = await runChild({ modulePath, settings }, Math.max(2000, deadline));
    } catch (error) {
        return { preflight: { status: 'failed' }, settings, runs: [], stopReason: error.message };
    }
    const report = await runLadder(settings, async count => {
        try {
            return await runChild({ modulePath, count, settings }, deadline);
        } catch (error) {
            return {
                environments: count,
                status: error instanceof BenchmarkLimit ? 'stopped' : 'failed',
                stopReason: error.message,
                requestedTransitions: count * settings.stepsPerEnvironment,
                // The subprocess could not report a confirmed partial count.
                validTransitions: null,
            };
        }
    });
    return { preflight, ...report };
}

function serveChild() {
    process.once('message', async ({ modulePath, count, settings }) => {
        let reply;
        try {
            const createRuntime = await loadRuntimeFactory(modulePath);
            const result = count === undefined
                ? await verifyRuntime(createRuntime, { concurrent: settings.mode === 'concurrent' })
                : await runStage(createRuntime, count, settings);
            reply = { ok: true, result };
        } catch (error) {
            reply = { ok: false, error: error.stack ?? String(error) };
        }
        process.send(reply, error => process.exit(error ? 1 : 0));
    });
}

async function main(args) {
    const { positionals, values } = parseArgs({
        args, allowPositionals: true,
        options: {
            counts: { type: 'string', default: defaultCounts.join(',') },
            steps: { type: 'string', default: '1000' },
            warmup: { type: 'string', default: '100' },
            'duration-ms': { type: 'string', default: '16' },
            mode: { type: 'string', default: 'serial' },
            'max-rss-mib': { type: 'string', default: '1024' },
            'max-wall-seconds': { type: 'string', default: '30' },
        },
    });
    assert.equal(positionals.length, 1,
        'Usage: node scripts/benchmark_standalone_runtime.mjs RUNTIME [--counts 1,2,4] [--steps 1000] [--mode serial|concurrent]');
    const report = await benchmarkModule(positionals[0], {
        counts: values.counts.split(',').map(Number),
        stepsPerEnvironment: Number(values.steps),
        warmupSteps: Number(values.warmup),
        durationMilliseconds: Number(values['duration-ms']),
        mode: values.mode,
        maxRssMiB: Number(values['max-rss-mib']),
        maxWallSeconds: Number(values['max-wall-seconds']),
    });
    console.log(JSON.stringify(report, null, 2));
    if (report.stopReason) process.exitCode = 2;
}

if (isEntrypoint(import.meta.url)) {
    try {
        if (process.send && process.argv[2] === '--internal-stage') serveChild();
        else await main(process.argv.slice(2));
    } catch (error) {
        console.error(error);
        process.exitCode = 1;
    }
}
