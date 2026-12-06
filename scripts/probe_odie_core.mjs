/** Check public Odie scene scheduling in Node with a generic counter. */
import assert from 'node:assert/strict';
import { Component } from '@goodboydigital/odie/lib/core/Component.js';
import { Scene } from '@goodboydigital/odie/lib/core/Scene.js';

class Counter extends Component {
    ticks = 0;
    milliseconds = 0;

    preupdate(time) {
        this.ticks++;
        this.milliseconds += time.deltaTime;
    }

    prerender() {
        throw new Error('The probe must never invoke rendering');
    }
}

function counterScene() {
    const scene = new Scene({ updateAndRender: false });
    return { scene, counter: scene.addSystem(Counter) };
}

function manualScene() {
    const { scene, counter } = counterScene();
    // Each scene reads its own injected clock. No browser or global clock shim.
    const clock = { deltaTime: 0, nextUpdate() {} };
    scene.time = clock;
    return {
        tick(milliseconds) {
            clock.deltaTime = milliseconds;
            scene.update();
        },
        observe() {
            return [counter.ticks, counter.milliseconds];
        },
        close() {
            scene.empty();
        },
    };
}

function run(schedule) {
    const scenes = [manualScene(), manualScene()];
    const trace = schedule.map(([scene, milliseconds]) => {
        scenes[scene].tick(milliseconds);
        return scenes.map((instance) => instance.observe());
    });
    scenes.forEach((scene) => scene.close());
    return trace;
}

const native = counterScene();
Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 25);
assert.equal(native.counter.ticks, 0);
native.scene.update();
assert.equal(native.counter.ticks, 1);
assert.ok(native.counter.milliseconds >= 20);
const nativeDelta = native.counter.milliseconds;
native.scene.empty();

const schedule = [[0, 10], [0, 20], [1, 7], [0, 5], [1, 13]];
const trace = run(schedule);
assert.deepEqual(trace, [
    [[1, 10], [0, 0]],
    [[2, 30], [0, 0]],
    [[2, 30], [1, 7]],
    [[3, 35], [1, 7]],
    [[3, 35], [2, 20]],
]);
assert.deepEqual(run(schedule), trace);
console.log(JSON.stringify({
    node: process.version,
    nativeWallClockDeltaMs: nativeDelta,
    manualTrace: trace,
    deterministic: true,
    renderCalls: 0,
}));
