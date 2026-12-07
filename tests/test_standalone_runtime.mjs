import assert from 'node:assert/strict';
import test from 'node:test';
import { verifyRuntime } from '../scripts/check_standalone_runtime.mjs';

// Generic accumulator exercises the runtime contract without game behavior.
function fixture({ shared = false, drift = false } = {}) {
    const closed = [];
    const sharedState = {};
    return {
        closed,
        createRuntime({ render }) {
            assert.equal(render, false);
            const state = shared ? sharedState : {};
            return {
                reset(seed) {
                    Object.assign(state, { value: seed, milliseconds: 0 });
                },
                step(action, milliseconds) {
                    state.value = (state.value * 31 + action) % 257;
                    state.milliseconds += milliseconds;
                },
                observe() {
                    if (drift) state.milliseconds++;
                    return state; // The verifier must snapshot observations at each tick.
                },
                get_simulation_time() {
                    return state.milliseconds;
                },
                close() {
                    closed.push(true);
                },
            };
        },
    };
}

test('verifies all five actions, same-instance resets, and interleaved traces', async () => {
    const { createRuntime, closed } = fixture();
    const report = await verifyRuntime(createRuntime, { idleMilliseconds: 1 });
    assert.deepEqual(report.actions, [0, 1, 2, 3, 4]);
    assert.deepEqual(report.seeds, [17, 91]);
    assert.equal(report.finalSimulationMilliseconds, 96);
    assert.equal(closed.length, 2);
});

test('detects state shared across runtime instances and closes both', async () => {
    const { createRuntime, closed } = fixture({ shared: true });
    await assert.rejects(verifyRuntime(createRuntime, { idleMilliseconds: 1 }), /instance isolation/);
    assert.equal(closed.length, 2);
});

test('rejects observations that advance simulated time', async () => {
    const { createRuntime, closed } = fixture({ drift: true });
    await assert.rejects(verifyRuntime(createRuntime, { idleMilliseconds: 1 }), /observation advanced/);
    assert.equal(closed.length, 1);
});

test('trace capture records a partial terminal step and stops the episode', async () => {
    const { captureActionTrace, compareActionTraces } = await import('../scripts/standalone_runtime.mjs');
    const plan = { seed: 10, steps: [[0, 16], [1, 17], [2, 18]] };
    const { createRuntime, closed } = terminalFixture();
    const trace = await captureActionTrace(createRuntime, plan);
    assert.equal(trace.steps.length, 2);
    assert.deepEqual(trace.steps.map(({ elapsedMilliseconds, terminated, reward }) =>
        [elapsedMilliseconds, terminated, reward]), [[16, false, 1], [3, true, -1]]);
    const other = structuredClone(trace);
    other.steps[1].observation.value++;
    assert.deepEqual(compareActionTraces(trace, other), {
        equivalent: false, firstDifference: { location: 'step', index: 1, field: 'observation' },
    });
    const incomplete = structuredClone(trace);
    incomplete.steps.pop();
    assert.throws(() => compareActionTraces(incomplete, incomplete), /ended without termination/);
    assert.equal(closed.length, 1);
});

test('contract checker resets before advancing a terminated instance', async () => {
    const { createRuntime } = terminalFixture();
    const report = await verifyRuntime(createRuntime, { idleMilliseconds: 1 });
    assert.deepEqual(report.actions, [0, 1, 2, 3, 4]);
    assert.equal(report.instanceIsolation, true);
});

test('benchmark admits valid observations, counts early deaths, and stops at RSS cap', async () => {
    const { benchmarkLadder } = await import('../scripts/benchmark_standalone_runtime.mjs');
    const { createRuntime, closed } = terminalFixture();
    const report = await benchmarkLadder(createRuntime, {
        counts: [1, 2], stepsPerEnvironment: 4, warmupSteps: 0, durationMilliseconds: 16,
        mode: 'concurrent',
    });
    assert.equal(report.stopReason, null);
    assert.deepEqual(report.runs.map(run => [
        run.validTransitions, run.terminalTransitions, run.simulationMilliseconds, run.measuredResets,
    ]), [[4, 2, 38, 1], [8, 4, 76, 2]]);
    assert.equal(closed.length, 3);

    const capped = await benchmarkLadder(createRuntime, {
        counts: [1, 2], stepsPerEnvironment: 4, maxRssMiB: 1,
    });
    assert.match(capped.stopReason, /RSS limit/);
    assert.equal(capped.runs.length, 1);
    assert.equal(capped.runs[0].validTransitions, 0);
});

test('benchmark keeps valid samples preceding an invalid transition', async () => {
    const { benchmarkLadder } = await import('../scripts/benchmark_standalone_runtime.mjs');
    const { createRuntime } = fixture();
    const report = await benchmarkLadder(args => {
        const runtime = createRuntime(args);
        return {
            ...runtime,
            observe() {
                return runtime.get_simulation_time() < 32 ? runtime.observe() : null;
            },
        };
    }, { counts: [1, 2], stepsPerEnvironment: 4, warmupSteps: 0 });
    assert.equal(report.runs.length, 1);
    assert.equal(report.runs[0].validTransitions, 1);
    assert.equal(report.runs[0].status, 'failed');
    assert.match(report.stopReason, /observe must return a state object/);
});

test('an explicit null terminal flag cannot produce a valid transition', async () => {
    const { captureActionTrace } = await import('../scripts/standalone_runtime.mjs');
    const { createRuntime } = fixture();
    await assert.rejects(captureActionTrace(args => {
        const runtime = createRuntime(args);
        return {
            ...runtime,
            step(action, duration) {
                runtime.step(action, duration);
                return { terminated: null };
            },
        };
    }, { seed: 0, steps: [[0, 16]] }), /terminated must be a boolean/);
});

test('concurrent preflight detects shared scratch that serial stepping cannot see', async () => {
    const { createRuntime } = fixture();
    let scratch;
    function racyRuntime(args) {
        const runtime = createRuntime(args);
        return {
            ...runtime,
            async step(action, duration) {
                scratch = action;
                await Promise.resolve();
                runtime.step(scratch, duration);
            },
        };
    }
    await verifyRuntime(racyRuntime, { idleMilliseconds: 1 });
    await assert.rejects(verifyRuntime(racyRuntime, { idleMilliseconds: 1, concurrent: true }),
        /concurrent instance isolation/);
});

function terminalFixture() {
    const closed = [];
    return {
        closed,
        createRuntime() {
            let value, milliseconds, actions;
            return {
                reset(seed) {
                    value = seed;
                    milliseconds = actions = 0;
                },
                step(action, duration) {
                    assert.ok(actions < 2, 'reset is required after termination');
                    const terminated = ++actions === 2;
                    value = (value * 31 + action) % 257;
                    milliseconds += terminated ? 3 : duration;
                    return { terminated, reward: terminated ? -1 : 1 };
                },
                observe() {
                    return { value };
                },
                get_simulation_time() {
                    return milliseconds;
                },
                close() {
                    closed.push(true);
                },
            };
        },
    };
}

test('benchmark subprocess watchdog stops a hung stage and preserves the last completed count', async () => {
    const { benchmarkModule } = await import('../scripts/benchmark_standalone_runtime.mjs');
    const { mkdtemp, rm, writeFile } = await import('node:fs/promises');
    const { tmpdir } = await import('node:os');
    const { join } = await import('node:path');
    const folder = await mkdtemp(join(tmpdir(), 'standalone-watchdog-'));
    const modulePath = join(folder, 'runtime.mjs');
    try {
        await writeFile(modulePath, `
let instances = 0;
export async function createRuntime() {
    if (++instances === 3) {
        await new Promise(resolve => setTimeout(resolve, 60000));
    }
    let milliseconds, value;
    return {
        reset(seed) { milliseconds = 0; value = seed; },
        step(action, duration) { milliseconds += duration; value += action; },
        observe() { return { value }; },
        get_simulation_time() { return milliseconds; },
        close() {},
    };
}
`);
        const report = await benchmarkModule(modulePath, {
            counts: [1, 3, 4], stepsPerEnvironment: 4, warmupSteps: 0, maxWallSeconds: 0.2,
        });
        assert.equal(report.runs[0].validTransitions, 4);
        assert.equal(report.runs[1].status, 'stopped');
        assert.match(report.stopReason, /watchdog/);
        assert.equal(report.runs.length, 2);
    } finally {
        await rm(folder, { recursive: true, force: true });
    }
});
