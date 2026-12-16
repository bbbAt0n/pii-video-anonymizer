// Procedural illustration of training progress, with a pulse travelling along the branch graph.
const PULSE_TAIL = 0.20;
const NODE_DELAY = 0.045;
const unit = value => Math.min(1, Math.max(0, value));
const TAU = Math.PI * 2;
const NO_OFFSET = [0, 0, 0];

function mulberry32(seed) {
  return function () {
    let t = (seed += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function norm([x, y, z]) {
  const d = Math.hypot(x, y, z) || 1;
  return [x / d, y / d, z / d];
}

function cross([ax, ay, az], [bx, by, bz]) {
  return [
    ay * bz - az * by,
    az * bx - ax * bz,
    ax * by - ay * bx,
  ];
}

/**
 * Builds the 3D Mycelial Cortex:
 * - Central pretrained soma sphere [0,0,0] (360 core nodes, base weights).
 * - 7 asynchronous feature pathways with strict causal parent-to-child timelines.
 * - Point cloud tube along each branch segment + dense terminal clusters.
 */
export function buildPulseCortex(seed = 2626) {
  const rng = mulberry32(seed);

  // 1. Central soma sphere (base pretrained weights)
  const soma = [];
  const somaN = 360;
  for (let i = 0; i < somaN; i++) {
    const phi = Math.acos(1 - 2 * ((i + 0.5) / somaN));
    const theta = Math.PI * (1 + Math.sqrt(5)) * i;
    const rr = 0.035 + 0.048 * Math.pow(rng(), 0.5);
    soma.push({
      x: rr * Math.sin(phi) * Math.cos(theta),
      y: rr * Math.cos(phi),
      z: rr * Math.sin(phi) * Math.sin(theta),
      nx: Math.sin(phi) * Math.cos(theta),
      ny: Math.cos(phi),
      nz: Math.sin(phi) * Math.sin(theta),
      size: 1.55,
      jitterPhase: rng() * Math.PI * 2,
      jitterFreq: 1.4 + rng() * 1.4,
    });
  }

  // 2. 7 distinct asynchronous feature pathways:
  // 4 face pathways (frontal, angled, small, occluded) + 3 plate pathways (std, two-row, low-light)
  const TRUNK_CONFIGS = [
    { dir: norm([0.0, -1.0, 0.14]),      kind: 'face',  startG: 0.00 },
    { dir: norm([0.92, -0.26, 0.28]),    kind: 'plate', startG: 0.06 },
    { dir: norm([-0.92, -0.26, -0.26]),  kind: 'face',  startG: 0.14 },
    { dir: norm([0.46, 0.82, -0.38]),    kind: 'plate', startG: 0.22 },
    { dir: norm([-0.48, 0.80, 0.40]),    kind: 'face',  startG: 0.30 },
    { dir: norm([0.06, 0.20, -0.96]),    kind: 'plate', startG: 0.38 },
    { dir: norm([-0.08, 0.20, 0.96]),   kind: 'face',  startG: 0.46 },
  ];

  const branches = [];
  const buds = [];

  const SOMA_RADIUS = 0.070;
  function createBranch(parent, dir, depth, maxDepth, len, kind, trunk, sibling = 0) {
    const start = parent ? parent.end : [dir[0] * SOMA_RADIUS, dir[1] * SOMA_RADIUS, dir[2] * SOMA_RADIUS];
    const end = [start[0] + dir[0]*len, start[1] + dir[1]*len, start[2] + dir[2]*len];
    const rEnd = Math.hypot(end[0], end[1], end[2]);
    if (rEnd > 0.88) {
      const s = 0.88 / rEnd;
      end[0] *= s; end[1] *= s; end[2] *= s;
    }
    const segLen = Math.hypot(end[0]-start[0], end[1]-start[1], end[2]-start[2]);
    const bDir = norm([end[0]-start[0], end[1]-start[1], end[2]-start[2]]);
    const up = Math.abs(bDir[1]) < 0.9 ? [0,1,0] : [1,0,0];
    const u = norm(cross(up, bDir));
    const v = norm(cross(bDir, u));

    const pathStart = parent ? parent.pathStart + parent.pathLength + sibling * 0.028 : 0;
    const pathLength = segLen + NODE_DELAY + (depth > 1 ? 0.035 : 0);
    const id = branches.length;
    const region = depth > 1 ? parent.region : id;
    const order = depth === 0 ? trunk.startG : trunk.startG + 0.16 + sibling * 0.19;

    const tubeR = Math.max(0.0055, 0.024 - depth * 0.0044);
    const nPts = depth === 0 ? 52 : (depth === 1 ? 28 : (depth === 2 ? 16 : 10));

    const points = [];
    for (let k = 0; k < nPts; k++) {
      const t = (k + 0.5 + 0.35 * (rng() - 0.5)) / nPts;
      const ang = rng() * Math.PI * 2;
      const rad = tubeR * (0.35 + 0.65 * rng());
      points.push({
        t, angle: ang, radius: rad,
        rate: 0.8 + rng() * 1.2,
        size: Math.max(1, 1.48 - depth * 0.09) * (0.92 + rng() * 0.16),
      });
    }

    // Pretraining exposes part of this same graph. Finetuning never changes its geometry.
    let pretrained = 0;
    if (depth === 0) pretrained = 1;
    if (depth === 1) pretrained = [1, 0.76, 0.61][sibling];
    if (depth === 2 && parent.pretrained === 1) pretrained = sibling === 0 ? 0.68 : 0.48;
    const branch = {
      id, parent, kind, start, end, region, order, u, v, pathStart, pathLength, points, pretrained,
    };
    branches.push(branch);

    if (depth >= 3) {
      const budCount = depth === 4 ? 14 : 8;
      for (let j = 0; j < budCount; j++) {
        const a = rng() * Math.PI * 2;
        const b = Math.acos(2 * rng() - 1);
        const length = 0.012 + rng() * 0.024;
        const offset = [length * Math.sin(b) * Math.cos(a), length * Math.cos(b), length * Math.sin(b) * Math.sin(a)];
        const delay = (j + rng()) / budCount * 0.09;
        buds.push({
          parent: branch, kind, region, start: end, end: end.map((value, i) => value + offset[i]),
          pretrained: 0,
          pathStart: pathStart + pathLength + delay, pathLength: length + NODE_DELAY,
          phase: a,
          size: 1.45 + rng() * 0.36,
        });
      }
    }

    if (depth >= maxDepth) return;
    const children = depth === 0 ? 3 : 2;
    for (let c = 0; c < children; c++) {
      const spread = depth === 0 ? 0.56 : (0.48 + depth * 0.09);
      const nextDir = norm([
        dir[0] + (rng() - 0.5) * 2 * spread,
        dir[1] + (rng() - 0.5) * 2 * spread,
        dir[2] + (rng() - 0.5) * 2 * spread,
      ]);
      const childKind = (depth === 1 && c === 1) ? (kind === 'face' ? 'plate' : 'face') : kind;

      createBranch(branch, nextDir, depth + 1, maxDepth, len * 0.72, childKind, trunk, c);
    }
  }

  TRUNK_CONFIGS.forEach((trunk) => {
    createBranch(null, trunk.dir, 0, 4, 0.28, trunk.kind, trunk);
  });

  return { soma, branches: branches.concat(buds.map((bud, i) => ({ ...bud, id: branches.length + i }))) };
}

export function createPulseSampler(cortex) {
  const { branches } = cortex;
  const groups = new Map();
  for (const edge of branches) {
    if (edge.pretrained === 1) continue;
    if (!groups.has(edge.region)) groups.set(edge.region, []);
    groups.get(edge.region).push(edge);
  }
  const ordered = [...groups.values()].sort(([a], [b]) => a.order - b.order);
  const completed = Float64Array.from(branches, edge => edge.pretrained);
  const adapted = new Float64Array(branches.length);
  const events = ordered.map(edges => {
    const prefix = [];
    for (let edge = edges[0].parent; edge; edge = edge.parent) prefix.unshift(edge);
    const path = prefix.concat(edges);
    const before = completed.slice();
    const beforeAdaptation = adapted.slice();
    const reach = Math.max(...edges.map(edge => edge.pathStart + edge.pathLength)) + PULSE_TAIL;
    for (const edge of edges) completed[edge.id] = 1;
    for (const edge of path) adapted[edge.id] = 1;
    return { edges, path, before, beforeAdaptation, reach };
  });

  const maxTreeReach = Math.max(...branches.map(edge => edge.pathStart + edge.pathLength));

  return function samplePulse(progress, seconds = null) {
    if (progress >= 1.0) {
      const extents = new Float64Array(branches.length).fill(1.0);
      const adaptation = new Float64Array(branches.length).fill(1.0);
      const segments = [];
      let head = 0;
      if (seconds !== null) {
        // Full-network inference pulses: periodic (every 2.4s), travelling across all pathways
        const cycle = 2.4;
        const phaseSec = seconds % cycle;
        const travelSec = 1.7; // 1.7s travelling, 0.7s refractory rest
        if (phaseSec < travelSec) {
          const normPhase = phaseSec / travelSec;
          head = normPhase * (maxTreeReach + PULSE_TAIL);
          const tail = head - PULSE_TAIL;
          for (const edge of branches) {
            const from = Math.max(0, (tail - edge.pathStart) / edge.pathLength);
            const to = Math.min(1.0, (head - edge.pathStart) / edge.pathLength);
            if (to - from > 1e-6) segments.push({ edge, from, to });
          }
        }
      }
      return { extents, adaptation, head, segments };
    }

    const position = unit(progress) * events.length;
    const index = Math.min(events.length - 1, Math.floor(position));
    const phase = position - index;
    const { edges, path, before, beforeAdaptation, reach } = events[index];
    const head = unit((phase - 0.035) / 0.93) * reach;
    const tail = head - PULSE_TAIL;
    const extents = before.slice();
    const adaptation = beforeAdaptation.slice();
    for (const edge of edges) {
      if (edge.parent && extents[edge.parent.id] < 1) continue;
      extents[edge.id] = head >= edge.pathStart + edge.pathLength
        ? 1 : Math.max(before[edge.id], (head - edge.pathStart) / edge.pathLength);
    }
    const segments = [];
    for (const edge of path) {
      const from = Math.max(0, (tail - edge.pathStart) / edge.pathLength);
      const to = Math.min(extents[edge.id], (head - edge.pathStart) / edge.pathLength);
      if (to - from > 1e-6) segments.push({ edge, from, to });
      adaptation[edge.id] = Math.max(adaptation[edge.id],
        unit((head - edge.pathStart - 0.03) / edge.pathLength));
    }
    return { extents, adaptation, head, segments };
  };
}

export function sampleParticle(edge, point, extent, seconds) {
  if (extent <= point.t) return null;
  const maturity = unit((extent - point.t) / 0.075);
  const phase = seconds * point.rate + point.angle;
  const travel = Math.min(0.10, point.t, extent - point.t);
  const t = point.t + Math.sin(phase * 2.4) * travel * 0.85;
  const angle = point.angle + phase * 1.5;
  const radius = point.radius * (0.82 + 0.20 * Math.sin(phase * 3 + point.t * TAU)) * maturity;
  const u = Math.cos(angle) * radius;
  const v = Math.sin(angle) * radius;
  return { t, offset: edge.u.map((axis, i) => axis * u + edge.v[i] * v), maturity };
}

export function createCortexCamera(cortex, width, height) {
  // Preserve the view of the original completed sculpture while enabling smooth 3D rotation.
  const defaultYaw = 2.39;
  const defaultPitch = 0.26;
  function rotateAngles([x, y, z], yAngle = defaultYaw, pAngle = defaultPitch) {
    const cY = Math.cos(yAngle), sY = Math.sin(yAngle);
    const cX = Math.cos(pAngle), sX = Math.sin(pAngle);
    const rotatedZ = x * sY + z * cY;
    const depth = y * sX + rotatedZ * cX;
    const perspective = 3.8 / (3.8 - depth * 0.55);
    return [(x * cY - z * sY) * perspective, (y * cX - rotatedZ * sX) * perspective, depth, perspective];
  }

  const projected = cortex.branches.flatMap(edge => [rotateAngles(edge.start), rotateAngles(edge.end)]);
  const xs = projected.map(point => point[0]);
  const ys = projected.map(point => point[1]);
  const xMin = Math.min(...xs), xMax = Math.max(...xs);
  const yMin = Math.min(...ys), yMax = Math.max(...ys);
  const scale = Math.min((width - 80) / (xMax - xMin), (height - 110) / (yMax - yMin));
  const cx = width / 2 - (xMin + xMax) * scale / 2;
  const cy = (height + 30) / 2 - (yMin + yMax) * scale / 2;
  return (position, yAngle = null, pAngle = null) => {
    const yaw = yAngle !== null ? yAngle : defaultYaw;
    const pitch = pAngle !== null ? pAngle : defaultPitch;
    const [x, y, z, perspective] = rotateAngles(position, yaw, pitch);
    return [cx + x * scale, cy + y * scale, z, perspective];
  };
}

function pulseLevel(frame, segment, t) {
  const trail = (frame.head - segment.edge.pathStart - t * segment.edge.pathLength) / PULSE_TAIL;
  if (trail < 0 || trail > 1) return 0;
  return Math.min(1, trail * 10 + 0.17) * (1 - trail) ** 1.7;
}

export function renderPulseCortex({ ctx, width, height, cortex, project, frame, seconds, colors, userAngles = null }) {
  ctx.fillStyle = colors.bg;
  ctx.fillRect(0, 0, width, height);
  ctx.strokeStyle = colors.divider;
  ctx.lineWidth = 1;
  ctx.strokeRect(0.5, 0.5, width - 1, height - 1);

  const curYaw = 2.39 + seconds * 0.20 + (userAngles?.yaw || 0);
  const curPitch = 0.26 + 0.05 * Math.sin(seconds * 0.32) + (userAngles?.pitch || 0);
  const proj = pos => project(pos, curYaw, curPitch);

  const dots = [];
  const active = new Map(frame.segments.map(segment => [segment.edge, segment]));
  const stems = { base: new Path2D(), face: new Path2D(), plate: new Path2D() };
  const tips = { face: new Path2D(), plate: new Path2D() };

  function projectAlong(edge, t, offset = NO_OFFSET) {
    return proj(edge.start.map((value, i) => value + (edge.end[i] - value) * t + offset[i]));
  }

  function addSegment(path, edge, from, to) {
    if (to <= from) return;
    const a = projectAlong(edge, from);
    const b = projectAlong(edge, to);
    path.moveTo(a[0], a[1]);
    path.lineTo(b[0], b[1]);
  }

  function addPoint([x, y, z, perspective], radius, color, maturity, level = 0) {
    const depth = Math.max(0.36, Math.min(0.94, (z + 1.10) / 1.68));
    dots.push({ x, y, z, radius: radius * perspective, color, alpha: depth * maturity, level, perspective });
  }

  // Soma points (gray pre-trained core nucleus — always charcoal/gray)
  const somaPulse = frame.head < 0.24 ? Math.sin((frame.head / 0.24) * Math.PI) : 0;
  for (const s of cortex.soma) {
    const drift = Math.sin(seconds * s.jitterFreq + s.jitterPhase) * 0.0075;
    addPoint(proj([s.x + s.nx * drift, s.y + s.ny * drift, s.z + s.nz * drift]), s.size, colors.ink, 0.78, somaPulse * 0.65);
  }

  for (const edge of cortex.branches) {
    const extent = frame.extents[edge.id];
    if (extent <= 0) continue;
    const color = colors[edge.kind];
    const signal = active.get(edge);
    if (!edge.points) {
      addSegment(tips[edge.kind], edge, 0, extent);
      const t = (0.85 + 0.15 * Math.sin(seconds * 3.2 + edge.phase)) * extent;
      addPoint(projectAlong(edge, t), edge.size, color, unit(extent * 2.5),
        signal ? pulseLevel(frame, signal, t) : 0);
      continue;
    }
    // Pretrained/base COCO backbone [0, edge.pretrained] stays charcoal/gray permanently.
    // Only newly grown domain-specific segments [edge.pretrained, extent] take color.
    if (edge.pretrained > 0) {
      addSegment(stems.base, edge, 0, Math.min(edge.pretrained, extent));
    }
    if (extent > edge.pretrained) {
      addSegment(stems[edge.kind], edge, edge.pretrained, extent);
    }
    for (const point of edge.points) {
      const pose = sampleParticle(edge, point, extent, seconds);
      if (!pose) continue;
      const isPretrained = pose.t <= edge.pretrained;
      addPoint(projectAlong(edge, pose.t, pose.offset), point.size, isPretrained ? colors.ink : color, pose.maturity,
        signal ? pulseLevel(frame, signal, pose.t) : 0);
    }
  }

  ctx.lineCap = 'round';
  ctx.strokeStyle = colors.ink;
  ctx.lineWidth = 1.6;
  ctx.globalAlpha = 0.48;
  ctx.stroke(stems.base);
  for (const kind of ['face', 'plate']) {
    ctx.strokeStyle = colors[kind];
    ctx.globalAlpha = 0.62;
    ctx.lineWidth = 1.55;
    ctx.stroke(stems[kind]);
    ctx.globalAlpha = 0.34;
    ctx.lineWidth = 0.85;
    ctx.stroke(tips[kind]);
  }

  dots.sort((a, b) => a.z - b.z);
  for (const point of dots) {
    ctx.fillStyle = point.color;
    ctx.globalAlpha = point.alpha;
    ctx.beginPath();
    ctx.arc(point.x, point.y, point.radius, 0, TAU);
    ctx.fill();
    if (point.level > 0.02) {
      ctx.fillStyle = colors.pulse;
      ctx.globalAlpha = point.level * 0.72;
      ctx.beginPath();
      ctx.arc(point.x, point.y, point.radius * (1 + point.level * 0.48), 0, TAU);
      ctx.fill();
    }
  }

  // Smooth glowing cobalt comet pulse traveling along parent trunks toward active tips
  const bands = Array.from({ length: 7 }, () => new Path2D());
  const heads = [];
  for (const segment of frame.segments) {
    const { edge, from, to } = segment;
    if (to <= from) continue;
    for (let i = 0; i < bands.length; i++) {
      const s = from + (to - from) * i / bands.length;
      const e = from + (to - from) * (i + 1) / bands.length;
      const level = pulseLevel(frame, segment, (s + e) / 2);
      if (level <= 0.01) continue;
      const band = bands[Math.min(bands.length - 1, Math.round(level * (bands.length - 1)))];
      addSegment(band, edge, s, e);
    }
    if (to < 1 && edge.points) {
      heads.push(projectAlong(edge, to));
    }
  }
  ctx.strokeStyle = colors.pulse;
  for (const [i, band] of bands.entries()) {
    ctx.globalAlpha = (i + 1) / bands.length * 0.56;
    ctx.lineWidth = 1.0 + i * 0.22;
    ctx.stroke(band);
  }

  ctx.fillStyle = colors.pulse;
  const spacing = 0.012;
  for (const segment of frame.segments) {
    const { edge, from, to } = segment;
    const first = Math.ceil((frame.head - edge.pathStart - to * edge.pathLength) / spacing);
    const last = Math.floor((frame.head - edge.pathStart - from * edge.pathLength) / spacing);
    for (let step = first; step <= last; step++) {
      const t = (frame.head - edge.pathStart - step * spacing) / edge.pathLength;
      const level = pulseLevel(frame, segment, t);
      if (level < 0.025) continue;
      const [x, y, , persp] = projectAlong(edge, t);
      ctx.globalAlpha = level;
      ctx.beginPath();
      ctx.arc(x, y, (0.75 + level * 1.85) * persp, 0, TAU);
      ctx.fill();
    }
  }
  for (const [hx, hy, , hPersp] of heads) {
    ctx.fillStyle = colors.pulse;
    ctx.globalAlpha = 0.90;
    ctx.beginPath();
    ctx.arc(hx, hy, 3.0 * hPersp, 0, TAU);
    ctx.fill();
  }
  ctx.globalAlpha = 1;
}
