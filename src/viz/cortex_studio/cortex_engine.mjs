// Real CP-2 monotonic telemetry loader + zero-gap 3D Mycelial Cortex neural growth engine.

export async function loadMonotonicTelemetry(modelKey = 'yolo26n_pii') {
  const url = `./data/${modelKey}_telemetry.jsonl`;
  const txt = await fetch(url).then(r => r.text());
  const raw = [];
  for (const line of txt.split('\n')) {
    const s = line.trim();
    if (!s) continue;
    const obj = JSON.parse(s);
    if (obj.type === 'epoch') raw.push(obj);
  }
  raw.sort((a, b) => a.epoch - b.epoch);

  // Compute monotonic cumulative high-water mark so grown branches NEVER shrink or pulse backward!
  const minM95 = raw[0]?.map50_95 ?? 0.39;
  const maxM95 = Math.max(...raw.map(r => r.map50_95), minM95 + 0.15);
  let bestM95 = minM95;
  let bestM50 = raw[0]?.map50 ?? 0.80;

  return raw.map((r, idx) => {
    bestM95 = Math.max(bestM95, r.map50_95);
    bestM50 = Math.max(bestM50, r.map50);
    const prog = idx / Math.max(1, raw.length - 1);
    const normM95 = Math.max(0, Math.min(1, (bestM95 - minM95) / Math.max(1e-5, maxM95 - minM95)));
    // Strictly non-decreasing cumulative knowledge curve (0 at Ep 1 -> 1 at Ep 50)
    const growth = Math.max(0, Math.min(1, 0.35 * prog + 0.65 * normM95));
    return {
      ...r,
      best_map50: bestM50,
      best_map50_95: bestM95,
      growth,
      progress: prog,
    };
  });
}

export function sampleMonotonicEpoch(epochs, epochFloat) {
  const maxEp = epochs.length;
  const ef = Math.max(1, Math.min(maxEp, epochFloat));
  const i0 = Math.min(maxEp - 1, Math.floor(ef) - 1);
  const i1 = Math.min(maxEp - 1, i0 + 1);
  const a = ef - Math.floor(ef);
  const e0 = epochs[i0], e1 = epochs[i1];
  const lerp = k => e0[k] + (e1[k] - e0[k]) * a;

  const growth = lerp('growth');
  const map50 = lerp('map50');
  const map50_95 = lerp('map50_95');
  const precision = lerp('precision');
  const recall = lerp('recall');
  const valBox = lerp('val_box_loss');
  const valCls = lerp('val_cls_loss');
  const valTotal = lerp('val_total_loss');
  const lr = lerp('lr');
  const done = ef >= maxEp - 0.01;

  let phase = 'Базовое ядро предобученной сети (до дообучения)';
  if (done) phase = 'Обучение завершено · нейросеть активна в боевом режиме';
  else if (ef >= 36) phase = 'Тонкая доводка терминальных синапсов (Cosine Decay)';
  else if (ef >= 14) phase = 'Активное наращивание признаков face и license_plate';
  else if (ef >= 2.5) phase = 'Прорастание первичных слоёв классификации ПДн';

  return {
    epoch: Math.round(ef),
    epochFloat: ef,
    totalEpochs: maxEp,
    growth,
    map50,
    map50_95,
    precision,
    recall,
    valBox,
    valCls,
    valTotal,
    lr,
    done,
    phase,
  };
}

function mulberry32(seed) {
  return () => {
    let t = (seed += 0x6D2B79F5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function norm(v) {
  const l = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / l, v[1] / l, v[2] / l];
}

/**
 * Generates a balanced 3D branching neural crown whose primary trunks ALL originate
 * directly at [0, 0, 0] (ZERO gap at center!) and strictly stay within R <= 0.88 (ZERO clipping!).
 */
export function buildCortexTree(seed = 2626) {
  const rng = mulberry32(seed);
  const branches = [];

  // 6 evenly distributed 3D primary trunks (octahedral + tilted symmetry) starting at exact [0, 0, 0]
  const golden = 0.618034;
  const primaryDirs = [
    norm([0.0, -1.0, 0.15]),
    norm([0.92, -0.25, 0.30]),
    norm([-0.92, -0.25, -0.28]),
    norm([0.45, 0.82, -0.40]),
    norm([-0.48, 0.80, 0.42]),
    norm([0.05, 0.22, -0.96]),
    norm([-0.08, 0.22, 0.96]),
  ];

  // Depth 0 base trunks are ALREADY visible at Epoch 1 (pretrained backbone!), then extend + branch with learning
  function recurse(start, dir, depth, maxDepth, len, kind, startG, parentPathDist) {
    const end = [
      start[0] + dir[0] * len,
      start[1] + dir[1] * len,
      start[2] + dir[2] * len,
    ];
    // Strict spherical containment R <= 0.88 so nothing ever clips at any 3D angle
    const r = Math.hypot(end[0], end[1], end[2]);
    if (r > 0.88) {
      const s = 0.88 / r;
      end[0] *= s; end[1] *= s; end[2] *= s;
    }

    const segLen = Math.hypot(end[0] - start[0], end[1] - start[1], end[2] - start[2]);
    branches.push({
      start,
      end,
      depth,
      kind,
      startG,
      duration: depth === 0 ? 0.18 : 0.16,
      pathStart: parentPathDist,
      pathEnd: parentPathDist + segLen,
      phaseOffset: rng() * Math.PI * 2,
    });

    if (depth >= maxDepth) return;

    const nChildren = depth === 0 ? 3 : 2;
    for (let c = 0; c < nChildren; c++) {
      const spread = depth === 0 ? 0.58 : (0.50 + depth * 0.10);
      const nextDir = norm([
        dir[0] + (rng() - 0.5) * 2 * spread,
        dir[1] + (rng() - 0.5) * 2 * spread,
        dir[2] + (rng() - 0.5) * 2 * spread,
      ]);
      const childKind = (depth === 1 && c === 1) ? (kind === 'face' ? 'plate' : 'face') : kind;
      const childStartG = Math.min(0.84, startG + 0.15 + rng() * 0.08 + (depth === 0 ? 0.04 : 0));
      recurse(end, nextDir, depth + 1, maxDepth, len * 0.72, childKind, childStartG, parentPathDist + segLen);
    }
  }

  primaryDirs.forEach((d, i) => {
    const kind = i % 2 === 0 ? 'face' : 'plate';
    // startG = -0.10 for depth 0 so pretrained stubs are ALREADY alive at Epoch 1!
    recurse([0, 0, 0], d, 0, 4, 0.28, kind, -0.08, 0);
  });

  return branches;
}

/**
 * Renders the 3D neural crown onto a 2D canvas.
 * @param {object} opts
 *   - ctx, width, height
 *   - branches: from buildCortexTree()
 *   - metrics: from sampleMonotonicEpoch()
 *   - seconds: continuous clock (NEVER freezes after Ep 50 so dynamics stay alive!)
 *   - mode: 'vector' | 'raster' (raster outputs crisp high-contrast white-on-black luminance for ITM Braille/Monitor/Halftone)
 *   - colors: { bg, ink, muted, divider, face, plate } (used in vector mode)
 */
export function renderCortexFrame({ ctx, width, height, branches, metrics, seconds, mode = 'raster', colors }) {
  const isRaster = mode === 'raster';

  ctx.fillStyle = isRaster ? '#000000' : colors.bg;
  ctx.fillRect(0, 0, width, height);

  const cx = width * 0.5;
  const cy = height * 0.5;
  // Strict 14% padding around R=0.88 bounding sphere -> GUARANTEED zero clipping!
  const scale = Math.min(width, height) * 0.44;

  // Continuous smooth 3D rotation (never stops at Epoch 50!)
  const rotY = seconds * 0.26;
  const rotX = 0.28 + 0.12 * Math.sin(seconds * 0.35);
  const cosY = Math.cos(rotY), sinY = Math.sin(rotY);
  const cosX = Math.cos(rotX), sinX = Math.sin(rotX);

  function proj(p) {
    const x1 = p[0] * cosY - p[2] * sinY;
    const z1 = p[0] * sinY + p[2] * cosY;
    const y2 = p[1] * cosX - z1 * sinX;
    const z2 = p[1] * sinX + z1 * cosX;
    // Gentle perspective for readable 3D depth without edge distortion
    const persp = 3.8 / (3.8 - z2 * 0.55);
    return [cx + x1 * scale * persp, cy + y2 * scale * persp, z2];
  }

  // Subtle concentric calibration rings (only faint in raster so they don't clutter Braille dots)
  if (!isRaster) {
    ctx.strokeStyle = colors.divider;
    ctx.lineWidth = 1;
    [0.30, 0.60, 0.92].forEach((r, idx) => {
      ctx.setLineDash(idx === 2 ? [] : [2, 5]);
      ctx.beginPath();
      ctx.arc(cx, cy, r * scale, 0, Math.PI * 2);
      ctx.stroke();
    });
    ctx.setLineDash([]);
  } else {
    // Very faint outer calibration ring for spatial frame in ASCII modes
    ctx.strokeStyle = 'rgb(75,75,75)';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(cx, cy, 0.92 * scale, 0, Math.PI * 2);
    ctx.stroke();
  }

  const g = metrics.growth;
  const drawList = [];
  let activeCount = 0;

  // Continuous living synaptic signal pulse wave travelling outward from soma [0,0,0] -> tips
  const waveSpeed = metrics.done ? 0.55 : 0.72;
  const wavePos = (seconds * waveSpeed) % 1.35; // cycles smoothly across path distance 0..1.35

  for (const b of branches) {
    // Depth 0 starts at 48% stub on Epoch 1 (pretrained knowledge!) and elongates to 100%
    let eased;
    if (b.depth === 0) {
      eased = 0.48 + 0.52 * Math.min(1, g / 0.22);
    } else {
      const localT = Math.max(0, Math.min(1, (g - b.startG) / b.duration));
      if (localT <= 0.01) continue;
      eased = 1 - Math.pow(1 - localT, 2.6);
    }

    activeCount++;
    const curEnd = [
      b.start[0] + (b.end[0] - b.start[0]) * eased,
      b.start[1] + (b.end[1] - b.start[1]) * eased,
      b.start[2] + (b.end[2] - b.start[2]) * eased,
    ];

    const p0 = proj(b.start);
    const p1 = proj(curEnd);
    const zMid = (p0[2] + p1[2]) * 0.5;
    const midDist = (b.pathStart + b.pathEnd) * 0.5;

    // Travelling synaptic pulse brightness boost along branch
    const dWave = Math.abs(midDist - wavePos);
    const pulse = Math.max(0, 1 - dWave / 0.16);

    drawList.push({
      z: zMid,
      p0, p1,
      depth: b.depth,
      kind: b.kind,
      eased,
      pulse,
    });
  }

  drawList.sort((a, b) => a.z - b.z);

  const widthFactor = width / 760;
  ctx.lineCap = 'round';

  for (const item of drawList) {
    const depthNorm = Math.max(0.24, Math.min(1.0, (item.z + 1.0) / 1.85));

    if (isRaster) {
      // High-contrast crisp luminance for ITM Braille / Old Monitor / Halftone
      const baseLum = (0.48 + 0.40 * depthNorm) * (item.depth <= 1 ? 1.0 : 0.88);
      const lum = Math.min(1.0, baseLum + item.pulse * 0.36);
      const gv = Math.round(lum * 255);
      ctx.strokeStyle = `rgb(${gv},${gv},${gv})`;
      ctx.lineWidth = Math.max(2.2, (6.2 - item.depth * 0.95) * (0.75 + 0.3 * depthNorm) * widthFactor);
      ctx.beginPath();
      ctx.moveTo(item.p0[0], item.p0[1]);
      ctx.lineTo(item.p1[0], item.p1[1]);
      ctx.stroke();

      // Luminous synaptic terminal node
      if (item.depth >= 2 && item.eased > 0.65) {
        const nodeR = (item.depth === 4 ? 3.2 : 4.2) * widthFactor * (1 + item.pulse * 0.35);
        const ng = Math.round(Math.min(1, 0.72 + item.pulse * 0.28) * 255);
        ctx.fillStyle = `rgb(${ng},${ng},${ng})`;
        ctx.beginPath();
        ctx.arc(item.p1[0], item.p1[1], nodeR, 0, Math.PI * 2);
        ctx.fill();
      }
    } else {
      ctx.globalAlpha = depthNorm;
      ctx.strokeStyle = item.depth <= 1 ? colors.ink : (item.kind === 'face' ? colors.face : colors.plate);
      ctx.lineWidth = Math.max(1.2, (5.2 - item.depth * 0.92 + item.pulse * 1.4) * (0.72 + 0.3 * depthNorm) * widthFactor);
      ctx.beginPath();
      ctx.moveTo(item.p0[0], item.p0[1]);
      ctx.lineTo(item.p1[0], item.p1[1]);
      ctx.stroke();

      // Travelling synaptic impulse bead along active branches
      if (item.pulse > 0.45) {
        const mx = (item.p0[0] + item.p1[0]) * 0.5;
        const my = (item.p0[1] + item.p1[1]) * 0.5;
        ctx.fillStyle = item.kind === 'face' ? colors.face : colors.plate;
        ctx.beginPath();
        ctx.arc(mx, my, 2.8 * widthFactor, 0, Math.PI * 2);
        ctx.fill();
      }

      if (item.depth >= 2 && item.eased > 0.65) {
        ctx.fillStyle = item.kind === 'face' ? colors.face : colors.plate;
        ctx.beginPath();
        ctx.arc(item.p1[0], item.p1[1], (item.depth === 4 ? 2.8 : 3.7) * widthFactor, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  // Seamless Central Pretrained Soma at exact [0, 0, 0] (ZERO gap!)
  ctx.globalAlpha = 1.0;
  const somaPulse = 1 + 0.10 * Math.sin(seconds * 3.0);
  const somaR = (isRaster ? 13 : 10) * widthFactor * somaPulse;
  if (isRaster) {
    ctx.fillStyle = '#ffffff';
    ctx.beginPath(); ctx.arc(cx, cy, somaR, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = '#000000';
    ctx.lineWidth = 2.4 * widthFactor;
    ctx.beginPath(); ctx.arc(cx, cy, somaR * 0.52, 0, Math.PI * 2); ctx.stroke();
  } else {
    ctx.fillStyle = colors.ink;
    ctx.beginPath(); ctx.arc(cx, cy, somaR, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = colors.bg;
    ctx.lineWidth = 2.2 * widthFactor;
    ctx.beginPath(); ctx.arc(cx, cy, somaR * 0.50, 0, Math.PI * 2); ctx.stroke();
  }

  return activeCount;
}
