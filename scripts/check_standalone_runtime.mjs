/** Verify and capture traces from a caller-supplied Node runtime. */
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { setTimeout as delay } from 'node:timers/promises';
import {
    advance, captureActionTrace, compareActionTraces, isEntrypoint, loadRuntimeFactory,
    snapshot, stringifyTrace, withRuntimes,
} from './standalone_runtime.mjs';

const schedules = [
    [[0, 16], [1, 17], [2, 18], [3, 21], [4, 24]],
    [[4, 24], [2, 18], [0, 16], [1, 17], [3, 21]],
];
const seeds = [17, 91];

async function start(runtime, seed) {
    await runtime.reset(seed);
    return { seed, episode: 0, milliseconds: 0, terminated: false,
        observation: await snapshot(runtime, 0, 'after reset') };
}

async function move(runtime, run, [action, duration], label) {
    if (run.terminated) {
        await runtime.reset(run.seed + ++run.episode);
        run.milliseconds = 0;
        await snapshot(runtime, 0, `${label}: after episode reset`);
    }
    const transition = await advance(runtime, action, duration, run.milliseconds, label);
    Object.assign(run, transition);
    return transition;
}

async function trace(runtime, seed, schedule, idleMilliseconds) {
    const run = await start(runtime, seed);
    const initial = run.observation;
    await delay(idleMilliseconds);
    assert.deepEqual(await snapshot(runtime, 0, 'idle after reset'), initial,
        'state changed while the runtime was idle');
    const transitions = [];
    for (const step of schedule) {
        transitions.push(await move(runtime, run, step, `after action ${step[0]}`));
    }
    await delay(idleMilliseconds);
    assert.deepEqual(await snapshot(runtime, run.milliseconds, 'idle after stepping'), run.observation,
        'state changed between explicit steps');
    return { initial, transitions };
}

export async function verifyRuntime(createRuntime, { idleMilliseconds = 60, concurrent = false } = {}) {
    return withRuntimes(createRuntime, async open => {
        const runtimes = [];
        const baselines = [];
        for (const [index, seed] of seeds.entries()) {
            const runtime = await open();
            runtimes.push(runtime);
            const schedule = schedules[index];
            const first = await trace(runtime, seed, schedule, idleMilliseconds);
            assert.deepEqual(await trace(runtime, seed, schedule, idleMilliseconds), first,
                `same-seed replay diverged for seed ${seed}`);
            baselines.push(first);
        }

        const runs = [];
        for (const [index, runtime] of runtimes.entries()) {
            runs.push(await start(runtime, seeds[index]));
            assert.deepEqual(runs[index].observation, baselines[index].initial,
                `instance isolation for seed ${seeds[index]} after reset`);
        }
        for (let tick = 0; tick < schedules[0].length; tick++) {
            for (const [index, runtime] of runtimes.entries()) {
                const label = `instance isolation for seed ${seeds[index]} at tick ${tick}`;
                const transition = await move(runtime, runs[index], schedules[index][tick], label);
                assert.deepEqual(transition, baselines[index].transitions[tick], label);
                const other = 1 - index;
                const state = await snapshot(runtimes[other], runs[other].milliseconds, label);
                assert.deepEqual(state, runs[other].observation, label);
            }
        }
        if (concurrent) {
            for (const [index, runtime] of runtimes.entries()) {
                runs[index] = await start(runtime, seeds[index]);
            }
            for (let tick = 0; tick < schedules[0].length; tick++) {
                const results = await Promise.allSettled(runtimes.map((runtime, index) =>
                    move(runtime, runs[index], schedules[index][tick], `concurrent tick ${tick}`)));
                for (const [index, result] of results.entries()) {
                    if (result.status === 'rejected') throw result.reason;
                    assert.deepEqual(result.value, baselines[index].transitions[tick],
                        `concurrent instance isolation for seed ${seeds[index]} at tick ${tick}`);
                }
            }
        }
        return {
            actions: schedules[0].map(([action]) => action),
            seeds: [...seeds],
            finalSimulationMilliseconds: runs[0].milliseconds,
            deterministicReplay: true,
            instanceIsolation: true,
            concurrentIsolationChecked: concurrent,
        };
    });
}

async function main(args) {
    const [command, ...rest] = args;
    const jsonFile = async file => JSON.parse(await readFile(file, 'utf8'));
    if (command === 'trace' && (rest.length === 2 || (rest.length === 3 && rest[2] === '--render'))) {
        const [modulePath, planPath, render] = rest;
        const plan = await jsonFile(planPath);
        const trace = await captureActionTrace(await loadRuntimeFactory(modulePath), plan, { render: !!render });
        console.log(stringifyTrace(trace));
    } else if (command === 'compare' && rest.length === 2) {
        const report = compareActionTraces(...await Promise.all(rest.map(jsonFile)));
        console.log(JSON.stringify(report, null, 2));
        if (!report.equivalent) process.exitCode = 2;
    } else if (command && !['trace', 'compare'].includes(command) && !rest.length) {
        console.log(JSON.stringify(await verifyRuntime(await loadRuntimeFactory(command)), null, 2));
    } else {
        throw new Error('Usage: node scripts/check_standalone_runtime.mjs RUNTIME\n'
            + '       node scripts/check_standalone_runtime.mjs trace RUNTIME PLAN.json [--render]\n'
            + '       node scripts/check_standalone_runtime.mjs compare TRACE_A.json TRACE_B.json');
    }
}

if (isEntrypoint(import.meta.url)) {
    try {
        await main(process.argv.slice(2));
    } catch (error) {
        console.error(error);
        process.exitCode = 1;
    }
}
