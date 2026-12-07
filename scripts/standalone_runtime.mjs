/** Common lifecycle and transition checks for caller-supplied Node runtimes. */
import assert from 'node:assert/strict';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { isDeepStrictEqual } from 'node:util';

const methods = ['reset', 'step', 'observe', 'get_simulation_time', 'close'];

export function isEntrypoint(url) {
    return !!process.argv[1] && url === pathToFileURL(resolve(process.argv[1])).href;
}

export async function loadRuntimeFactory(modulePath) {
    const { createRuntime } = await import(pathToFileURL(resolve(modulePath)).href);
    assert.equal(typeof createRuntime, 'function', 'module must export createRuntime');
    return createRuntime;
}

export async function withRuntimes(createRuntime, operation) {
    assert.equal(typeof createRuntime, 'function', 'module must export createRuntime');
    const active = new Set();
    let failure;
    try {
        return await operation(async (render = false) => {
            const runtime = await createRuntime({ render });
            assert.ok(!active.has(runtime), 'factory returned an existing runtime instance');
            if (typeof runtime?.close === 'function') active.add(runtime);
            for (const method of methods) {
                assert.equal(typeof runtime?.[method], 'function', `runtime must implement ${method}()`);
            }
            return runtime;
        });
    } catch (error) {
        failure = error;
        throw error;
    } finally {
        const results = await Promise.allSettled(Array.from(active, async runtime => runtime.close()));
        const errors = results.filter(result => result.status === 'rejected').map(result => result.reason);
        if (errors.length) {
            if (failure) errors.unshift(failure);
            throw new AggregateError(errors, 'runtime cleanup failed');
        }
    }
}

export async function snapshot(runtime, milliseconds, label) {
    assert.equal(await runtime.get_simulation_time(), milliseconds, `${label}: unexpected simulation time`);
    const state = await runtime.observe();
    verifyObservation(state, label);
    const copy = structuredClone(state);
    assert.equal(await runtime.get_simulation_time(), milliseconds, `${label}: observation advanced simulation time`);
    return copy;
}

function verifyObservation(state, label) {
    assert.ok(state !== null && typeof state === 'object', `${label}: observe must return a state object`);
}

function verifyAction(action, duration) {
    assert.ok(Number.isInteger(action) && action >= 0 && action <= 4, 'action must be an integer from 0 to 4');
    assert.ok(Number.isSafeInteger(duration) && duration > 0, 'step duration must be positive integer milliseconds');
}

function verifyStepResult(before, milliseconds, duration, terminated, reward, label) {
    assert.equal(typeof terminated, 'boolean', `${label}: terminated must be a boolean`);
    assert.ok(reward === null || Number.isFinite(reward), `${label}: reward must be finite`);
    const elapsed = milliseconds - before;
    assert.ok(Number.isSafeInteger(milliseconds) && elapsed >= 0
        && (terminated ? elapsed <= duration : elapsed === duration),
    `${label}: unexpected simulation time after stepping`);
    return elapsed;
}

export async function advance(runtime, action, duration, before, label) {
    verifyAction(action, duration);
    assert.equal(await runtime.get_simulation_time(), before, `${label}: simulation time changed before stepping`);
    const result = await runtime.step(action, duration);
    assert.ok(result === undefined || (result !== null && typeof result === 'object' && !Array.isArray(result)),
        `${label}: step must return an object or undefined`);
    const { terminated = false, reward } = result ?? {};
    assert.ok(reward === undefined || Number.isFinite(reward), `${label}: reward must be finite`);
    const milliseconds = await runtime.get_simulation_time();
    const elapsedMilliseconds = verifyStepResult(before, milliseconds, duration, terminated, reward ?? null, label);
    const observation = await snapshot(runtime, milliseconds, label);
    return { action, duration, milliseconds, elapsedMilliseconds, terminated, reward: reward ?? null, observation };
}

function verifyPlan(plan) {
    assert.ok(plan && typeof plan === 'object', 'action plan must be an object');
    const { seed, steps } = plan;
    assert.ok(Number.isSafeInteger(seed) && seed >= 0, 'seed must be a nonnegative safe integer');
    assert.ok(Array.isArray(steps) && steps.length, 'action plan must contain steps');
    for (const step of steps) {
        assert.ok(Array.isArray(step) && step.length === 2, 'steps must be [action, duration] pairs');
        verifyAction(...step);
    }
}

export async function captureActionTrace(createRuntime, plan, { render = false } = {}) {
    verifyPlan(plan);
    const schedule = { seed: plan.seed, steps: plan.steps.map(step => [...step]) };
    return withRuntimes(createRuntime, async open => {
        const runtime = await open(render);
        await runtime.reset(schedule.seed);
        const initial = await snapshot(runtime, 0, 'after reset');
        const steps = [];
        let before = 0;
        for (const [index, [action, duration]] of schedule.steps.entries()) {
            const transition = await advance(runtime, action, duration, before, `step ${index}`);
            steps.push(transition);
            if (transition.terminated) break;
            before = transition.milliseconds;
        }
        return { version: 1, plan: schedule, render, initial, steps };
    });
}

function verifyTrace(trace) {
    assert.equal(trace?.version, 1, 'unsupported or missing trace version');
    verifyPlan(trace.plan);
    verifyObservation(trace.initial, 'initial trace observation');
    assert.ok(Array.isArray(trace.steps) && trace.steps.length <= trace.plan.steps.length,
        'trace exceeds action plan length or is missing steps');
    let before = 0;
    let terminated = false;
    for (const [index, transition] of trace.steps.entries()) {
        const label = `trace step ${index}`;
        assert.ok(!terminated, `${label}: trace continued after termination`);
        assert.ok(transition && typeof transition === 'object', `${label}: missing transition data`);
        const { action, duration, milliseconds, elapsedMilliseconds, reward, observation } = transition;
        assert.deepEqual([action, duration], trace.plan.steps[index], `${label}: action plan mismatch`);
        terminated = transition.terminated;
        assert.equal(elapsedMilliseconds,
            verifyStepResult(before, milliseconds, duration, terminated, reward, label),
            `${label}: elapsed milliseconds mismatch`);
        verifyObservation(observation, label);
        before = milliseconds;
    }
    assert.ok(terminated || trace.steps.length === trace.plan.steps.length, 'trace ended without termination');
}

export function compareActionTraces(left, right) {
    function mismatch(location, details = {}) {
        return { equivalent: false, firstDifference: { location, ...details } };
    }
    verifyTrace(left);
    verifyTrace(right);
    if (!isDeepStrictEqual(left.plan, right.plan)) return mismatch('plan');
    if (!isDeepStrictEqual(left.initial, right.initial)) return mismatch('initial');
    for (let index = 0; index < Math.min(left.steps.length, right.steps.length); index++) {
        const first = left.steps[index];
        const second = right.steps[index];
        for (const field of Object.keys({ ...first, ...second })) {
            if (!isDeepStrictEqual(first[field], second[field])) return mismatch('step', { index, field });
        }
    }
    if (left.steps.length !== right.steps.length) {
        return mismatch('length', { left: left.steps.length, right: right.steps.length });
    }
    return { equivalent: true, comparedSteps: left.steps.length };
}

export function stringifyTrace(trace) {
    const document = JSON.stringify(trace, (_key, value) => {
        const kind = typeof value;
        assert.ok(kind !== 'undefined' && kind !== 'bigint' && kind !== 'function' && kind !== 'symbol'
            && (kind !== 'number' || Number.isFinite(value)),
        'trace observations must contain only finite JSON data');
        return value;
    }, 2);
    assert.deepEqual(JSON.parse(document), trace, 'trace observations must be JSON round-trip safe');
    return document;
}
