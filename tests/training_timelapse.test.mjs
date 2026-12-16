import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import {
  buildStageSegments, createTimeline, FPS, GROWTH_HEIGHT, GROWTH_WIDTH, loadTrainingRun,
} from '../src/viz/pointcloud_studio/timelapse_scene.mjs';
import {
  buildPulseCortex, createCortexCamera, createPulseSampler, sampleParticle,
} from '../src/viz/pointcloud_studio/pointcloud_engine.mjs';

test('the frame metrics use the saved validation log and held-out benchmark', async t => {
  t.mock.method(globalThis, 'fetch', async url => new Response(await readFile(url)));
  const { epochs, testMetrics } = await loadTrainingRun('stage1');

  assert.equal(epochs.length, 50);
  assert.deepEqual([epochs[0].l1, epochs[29].l1, epochs[49].l1], [0.0127, 0.00934, 0.00796]);
  assert.deepEqual([epochs[0].f1, epochs[29].f1, epochs[49].f1].map(value => value.toFixed(3)),
    ['0.799', '0.895', '0.899']);
  assert.equal(epochs[49].map50, 0.90887);
  assert.deepEqual(testMetrics, [0.9271, 0.8966, 0.9576]);
});

test('full evolution mode seamlessly extends stage 1 through night+blur and v2 distillation', async t => {
  t.mock.method(globalThis, 'fetch', async url => new Response(await readFile(url)));
  const { epochs, testMetrics, nightMetric, stageBoundaries } = await loadTrainingRun('full');

  assert.equal(epochs.length, 115);
  assert.equal(stageBoundaries.length, 2);
  assert.deepEqual(stageBoundaries.map(b => b.index), [50, 90]);
  assert.equal(epochs[0].stageIndex, 1);
  assert.equal(epochs[50].stageIndex, 2);
  assert.equal(epochs[90].stageIndex, 3);
  assert.equal(epochs[114].epoch, 115);
  assert.ok(epochs[114].map50 > 0.90);
  assert.ok(testMetrics[0] > 0.92);
  assert.ok(nightMetric > 0.65);

  const segments = buildStageSegments(epochs, stageBoundaries, 1264, 1854, 18);
  assert.equal(segments.length, 3);
  assert.deepEqual(segments.map(s => s.count), [50, 40, 25]);
  assert.ok(segments[1].left - segments[0].right >= 17.9);
  assert.ok(segments[2].left - segments[1].right >= 17.9);
  assert.ok(Math.abs(segments[2].right - 1854) < 1e-6);

  const s2 = await loadTrainingRun('stage2');
  const s3 = await loadTrainingRun('stage3');
  assert.equal(s2.epochs.length, 40);
  assert.equal(s3.epochs.length, 25);
  assert.equal(s2.stageBoundaries.length, 0);
  assert.equal(s3.stageBoundaries.length, 0);
});

test('the default export covers all epochs with a four-second final hold', () => {
  const timeline = createTimeline(50, 2);

  assert.equal(timeline.frameCount, 1800);
  assert.equal(timeline.timeAtEpoch(1), 1.5);
  assert.equal(timeline.timeAtEpoch(50), 26);
  assert.equal(timeline.progressAt(0), 0);
  assert.ok(timeline.progressAt(26 - 1 / FPS) < 1);
  assert.equal(timeline.progressAt(26), 1);
  assert.equal(timeline.progressAt((timeline.frameCount - 1) / FPS), 1);
  assert.equal(timeline.duration - timeline.finalStart, 4);
});

test('throughout the export buds and branches grow continuously from reached junctions', () => {
  const cortex = buildPulseCortex();
  const sample = createPulseSampler(cortex);
  const timeline = createTimeline(50, 2);
  for (const edge of cortex.branches) {
    if (edge.parent) {
      assert.equal(edge.start, edge.parent.end);
      assert.ok(edge.pathStart >= edge.parent.pathStart + edge.parent.pathLength);
    } else {
      assert.equal(edge.pretrained, 1);
    }
  }
  let previous = sample(0).extents;
  assert.ok(previous.every((extent, id) => extent === cortex.branches[id].pretrained));
  for (let frame = 1; frame < timeline.frameCount; frame++) {
    const { extents, head, segments } = sample(timeline.progressAt(frame / FPS));
    const growthRegions = new Set();
    for (const edge of cortex.branches) {
      const extent = extents[edge.id];
      const delta = extent - previous[edge.id];
      assert.ok(delta >= -1e-9, `Edge ${edge.id} receded at frame ${frame}`);
      if (extent > 0 && edge.parent) assert.equal(extents[edge.parent.id], 1);
      if (delta <= 1e-9) continue;

      // No advancing tip can outrun the pulse or jump across the frame in question.
      assert.ok(edge.pathStart + extent * edge.pathLength <= head + 1e-9);
      assert.ok(delta * edge.pathLength < 0.033, `Edge ${edge.id} jumped at frame ${frame}`);
      growthRegions.add(edge.region);
    }
    const trunks = new Set();
    const activeLimbs = new Set();
    for (const { edge, from, to } of segments) {
      assert.ok(from < to && to <= extents[edge.id]);
      let trunk = edge;
      while (trunk.parent) trunk = trunk.parent;
      trunks.add(trunk.id);
      if (edge.parent) activeLimbs.add(edge.region);
    }
    assert.ok(trunks.size <= 1, `Multiple trunks lit at frame ${frame}`);
    assert.ok(activeLimbs.size <= 1, `Multiple limbs lit at frame ${frame}`);
    assert.ok(growthRegions.size <= 1, `Multiple regions grew at frame ${frame}`);
    previous = extents;
  }
  assert.ok(previous.every(extent => extent === 1));
});

test('the sculpture matches the surface-rooted cortex geometry', () => {
  const { soma, branches } = buildPulseCortex();
  const shape = [soma, branches.map(edge => [
    edge.start, edge.end, edge.parent?.id, edge.kind, edge.points, edge.phase, edge.size,
  ])];
  const digest = createHash('sha256').update(JSON.stringify(shape)).digest('hex');
  assert.equal(digest, '972d6f98c2d5a110e626e909189489ba46050ecad9cf7e7dffe5e157f29dcfba');

  const initial = branches.filter(edge => edge.pretrained > 0);
  assert.equal(initial.filter(edge => !edge.parent).length, 7);
  assert.ok(initial.some(edge => edge.pretrained < 1));
  for (const edge of initial) {
    if (edge.parent) assert.equal(edge.parent.pretrained, 1);
  }
});

test('one camera covers the pretrained volume and the final shape with room for moving points', () => {
  const cortex = buildPulseCortex();
  const project = createCortexCamera(cortex, GROWTH_WIDTH, GROWTH_HEIGHT);
  for (const edge of cortex.branches) {
    const padding = 24;
    for (const position of [edge.start, edge.end]) {
      const [x, y] = project(position);
      assert.ok(x - padding > 12 && x + padding < GROWTH_WIDTH - 12);
      assert.ok(y - padding > 34 && y + padding < GROWTH_HEIGHT - 12);
    }
  }
  const base = cortex.branches.filter(edge => edge.pretrained > 0).map(edge =>
    project(edge.start.map((value, i) => value + (edge.end[i] - value) * edge.pretrained)));
  const baseWidth = Math.max(...base.map(([x]) => x)) - Math.min(...base.map(([x]) => x));
  const baseHeight = Math.max(...base.map(([,y]) => y)) - Math.min(...base.map(([,y]) => y));
  assert.ok(baseWidth > GROWTH_WIDTH * 0.37 && baseHeight > GROWTH_HEIGHT * 0.54, `${baseWidth}×${baseHeight}`);
});

test('particles move in three dimensions while staying inside the visible connection', () => {
  const { branches: [edge] } = buildPulseCortex();
  const point = edge.points[Math.floor(edge.points.length / 2)];
  assert.equal(sampleParticle(edge, point, point.t, 0), null);

  const extent = point.t + 0.15;
  const poses = Array.from({ length: 180 }, (_, i) => sampleParticle(edge, point, extent, i / FPS));
  assert.ok(Math.max(...poses.map(({ t }) => t)) - Math.min(...poses.map(({ t }) => t)) > 0.08);
  assert.ok(poses.some(({ offset }) => Math.hypot(...offset.map((value, i) => value - poses[0].offset[i])) > 0.003));
  for (const pose of poses) {
    assert.ok(pose.t >= 0 && pose.t <= extent);
    assert.ok(Math.hypot(...pose.offset) <= point.radius * 1.03);
  }
});
