/** Public Odie scheduling probe and a generic Node runtime fixture. */
import assert from 'node:assert/strict';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { Component } from '@goodboydigital/odie/lib/core/Component.js';
import { Scene } from '@goodboydigital/odie/lib/core/Scene.js';

class Counter extends Component {
    ticks = 0;
    milliseconds = 0;
    value = 0;

    preupdate(time) {
        this.ticks++;
        this.milliseconds += time.deltaTime;
        this.value = (this.value * 31 + (time.action ?? 0)) % 1009;
    }

    prerender() {
        throw new Error('The public-core fixture has no renderer');
    }
}

function counterScene() {
    const scene = new Scene({ updateAndRender: false });
    return { scene, counter: scene.addSystem(Counter) };
}

export function createRuntime({ render = false } = {}) {
    assert.equal(render, false, 'The public-core fixture has no renderer');
    const { scene, counter } = counterScene();
    const clock = { action: 0, deltaTime: 0, nextUpdate() {} };
    scene.time = clock;
    let closed = false;
    const episodeMilliseconds = 257;

    return {
        reset(seed) {
            assert.ok(!closed, 'runtime is closed');
            assert.ok(Number.isSafeInteger(seed) && seed >= 0, 'invalid seed');
            counter.ticks = 0;
            counter.milliseconds = 0;
            counter.value = seed % 1009;
        },
        step(action, milliseconds) {
            assert.ok(!closed, 'runtime is closed');
            assert.ok(counter.milliseconds < episodeMilliseconds, 'reset required after termination');
            clock.action = action;
            clock.deltaTime = Math.min(milliseconds, episodeMilliseconds - counter.milliseconds);
            scene.update();
            return { terminated: counter.milliseconds === episodeMilliseconds };
        },
        observe() {
            return { ticks: counter.ticks, value: counter.value };
        },
        get_simulation_time() {
            return counter.milliseconds;
        },
        close() {
            if (!closed) scene.empty();
            closed = true;
        },
    };
}

function runProbe() {
    const native = counterScene();
    Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 25);
    assert.equal(native.counter.ticks, 0);
    native.scene.update();
    assert.equal(native.counter.ticks, 1);
    assert.ok(native.counter.milliseconds >= 20);
    const nativeDelta = native.counter.milliseconds;
    native.scene.empty();

    const schedule = [[0, 10], [0, 20], [1, 7], [0, 5], [1, 13]];
    function trace() {
        const runtimes = [createRuntime(), createRuntime()];
        for (const runtime of runtimes) runtime.reset(17);
        try {
            return schedule.map(([index, milliseconds]) => {
                runtimes[index].step(0, milliseconds);
                return runtimes.map(runtime => [runtime.observe().ticks, runtime.get_simulation_time()]);
            });
        } finally {
            for (const runtime of runtimes) runtime.close();
        }
    }
    const manualTrace = trace();
    assert.deepEqual(manualTrace, [
        [[1, 10], [0, 0]],
        [[2, 30], [0, 0]],
        [[2, 30], [1, 7]],
        [[3, 35], [1, 7]],
        [[3, 35], [2, 20]],
    ]);
    assert.deepEqual(trace(), manualTrace);
    console.log(JSON.stringify({
        node: process.version,
        nativeWallClockDeltaMs: nativeDelta,
        manualTrace,
        deterministic: true,
        renderCalls: 0,
    }));
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
    runProbe();
}
