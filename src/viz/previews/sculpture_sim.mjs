// Shared deterministic simulation & Canvas 2D 3D geometry sources (zero external deps, zero WebGL).

export function simulateMetrics(epochFloat, totalEpochs = 50) {
  const e = Math.max(1, Math.min(totalEpochs, epochFloat));
  const t = (e - 1) / Math.max(1, totalEpochs - 1); // 0..1

  // Realistic exponential decay + small batch-level jitter that calms down with convergence
  const jitterAmp = (1 - t) * 0.08 + 0.008;
  const wave = Math.sin(e * 17.3) * 0.5 + Math.cos(e * 31.7) * 0.35;
  const boxLoss = Math.max(0.42, 1.85 * Math.exp(-3.1 * t) + 0.44 + wave * jitterAmp);
  const clsLoss = Math.max(0.26, 2.35 * Math.exp(-3.8 * t) + 0.28 + Math.cos(e * 23.1) * jitterAmp * 0.8);
  const totalLoss = boxLoss + clsLoss;

  // mAP updates once per completed epoch (step-like with smooth interpolation feel)
  const valEpoch = Math.floor(e);
  const vt = (valEpoch - 1) / Math.max(1, totalEpochs - 1);
  const map50 = Math.min(0.934, 0.14 + 0.794 * (1 - Math.exp(-4.6 * vt)));
  const map5095 = Math.min(0.678, 0.06 + 0.618 * (1 - Math.exp(-3.8 * vt)));
  const faceMap50 = Math.min(0.912, map50 - 0.022 + 0.008 * Math.sin(valEpoch));
  const plateMap50 = Math.min(0.956, map50 + 0.022 - 0.006 * Math.cos(valEpoch));

  // Cosine LR schedule 0.01 -> 0.0001
  const lr = 0.0001 + 0.0099 * 0.5 * (1 + Math.cos(Math.PI * t));
  const batch = Math.min(191, Math.max(1, Math.floor((e - Math.floor(e)) * 191) + 1));

  // RTX 4070 plausible thermal/power envelope (settled at end)
  const done = t >= 0.999;
  const gpuTemp = done ? 44 : Math.round(54 + 11 * Math.sin(Math.min(1, t * 4) * Math.PI * 0.5) + Math.sin(e * 2.1) * 1.5);
  const gpuWatts = done ? 24 : Math.round(146 + 14 * Math.sin(e * 3.7));
  const vramGb = done ? 1.8 : 4.6;

  // Normalized artistic drivers
  const chaos = Math.max(0, Math.min(1, (totalLoss - 0.70) / 3.45)); // 1 at start -> 0 at end
  const order = Math.max(0, Math.min(1, (map50 - 0.14) / 0.80));       // 0 at start -> 1 at end
  const energy = done ? 0.0 : Math.max(0.08, lr / 0.01);

  let phase = 'Инициализация весов · высокий хаос';
  if (done) phase = 'Сходимость достигнута · скульптура зафиксирована';
  else if (t > 0.75) phase = 'Тонкая доводка (Cosine Decay) · стабилизация';
  else if (t > 0.35) phase = 'Формирование структуры · рост mAP@50';
  else if (t > 0.12) phase = 'Активное обучение признаков (face + plate)';

  return {
    epoch: Math.floor(e),
    epochFloat: e,
    totalEpochs,
    batch,
    totalBatches: 191,
    progress: t,
    boxLoss,
    clsLoss,
    totalLoss,
    map50,
    map5095,
    faceMap50,
    plateMap50,
    lr,
    gpuTemp,
    gpuWatts,
    vramGb,
    chaos,
    order,
    energy,
    done,
    phase,
  };
}

/**
 * Procedural 3D Neural Weave Torus onto a 2D grayscale luminance canvas.
 * Specifically designed for ITM scoped Braille / Amber Glow / Old Monitor (simple 3D torus family).
 */
export function createNeuralWeaveSource() {
  const off = document.createElement('canvas');
  const ctx = off.getContext('2d');

  return function renderFrame({ seconds, width, height }, metrics) {
    if (off.width !== width || off.height !== height) {
      off.width = width;
      off.height = height;
    }
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, width, height);

    const cx = width * 0.5;
    const cy = height * 0.5;
    const scale = Math.min(width, height) * 0.285;

    const { chaos, order, energy, done } = metrics;
    const phaseTime = done ? 18.0 : seconds * (0.28 + energy * 0.55);

    // Camera tilt slowly settles into a balanced 3/4 sculptural angle
    const rotY = phaseTime * 0.52;
    const rotX = 0.62 + 0.20 * Math.sin(phaseTime * 0.4) * (0.20 + chaos * 0.80);
    const cosY = Math.cos(rotY), sinY = Math.sin(rotY);
    const cosX = Math.cos(rotX), sinX = Math.sin(rotX);

    const R = 1.05;                    // Major radius
    const rBase = 0.36 + 0.07 * chaos; // Minor tube radius tightens as mAP grows
    const strands = 22;                // Crisp interwoven filaments (clear negative space between threads)
    const steps = 108;                 // Smooth curve resolution

    const segments = [];

    for (let s = 0; s < strands; s++) {
      const vOffset = (s / strands) * Math.PI * 2;
      const twist = 2.0 + Math.round(order * 2.0);
      const isHighlightStrand = s % 3 === 0;
      let prev = null;

      for (let i = 0; i <= steps; i++) {
        const u = (i / steps) * Math.PI * 2;
        const v = vOffset + u * (2.0 + 1.0 * order);

        // Harmonic 3D turbulence driven by real Loss (chaos)
        const turb1 = Math.sin(u * 3 + phaseTime * 2.2 + s * 0.57) * Math.cos(v * 2 - phaseTime * 1.4);
        const turb2 = Math.cos(u * 5 - phaseTime * 1.7 + s * 0.31) * Math.sin(u * 2 + v);
        const radialNoise = chaos * (0.36 * turb1 + 0.18 * turb2);
        const zNoise = chaos * 0.30 * Math.sin(u * 4 + s * 0.5 + phaseTime * 2.0);

        const r = rBase + radialNoise;
        const x0 = (R + r * Math.cos(v)) * Math.cos(u);
        const y0 = (R + r * Math.cos(v)) * Math.sin(u);
        const z0 = r * Math.sin(v) + zNoise;

        // 3D rotation
        const x1 = x0 * cosY - z0 * sinY;
        const z1 = x0 * sinY + z0 * cosY;
        const y2 = y0 * cosX - z1 * sinX;
        const z2 = y0 * sinX + z1 * cosX;

        const persp = 3.4 / (3.4 - z2 * 0.62);
        const px = cx + x1 * scale * persp;
        const py = cy + y2 * scale * persp;

        // Surface normal for directional studio lighting (strong light/dark thread hierarchy)
        const nx = Math.cos(v) * Math.cos(u);
        const ny = Math.cos(v) * Math.sin(u);
        const nz = Math.sin(v);
        const n1x = nx * cosY - nz * sinY;
        const n1z = nx * sinY + nz * cosY;
        const n2y = ny * cosX - n1z * sinX;
        const n2z = ny * sinX + n1z * cosX;

        const diff = Math.max(0, -0.52 * n1x - 0.48 * n2y + 0.70 * n2z);
        const spec = Math.pow(diff, 4.0) * 0.55;
        const depthFade = Math.max(0.10, Math.min(1.0, (z2 + 1.45) / 2.7));
        const pulse = (0.12 + 0.20 * energy) * Math.pow(0.5 + 0.5 * Math.sin(u * twist - phaseTime * 2.4 + s * 0.5), 4);
        const strandBoost = isHighlightStrand ? 1.0 : 0.68;
        const lum = Math.min(1.0, (0.08 + diff * 0.66 + spec + pulse) * depthFade * strandBoost);

        if (prev) {
          segments.push({
            z: (prev.z + z2) * 0.5,
            x1: prev.x,
            y1: prev.y,
            x2: px,
            y2: py,
            lum,
            w: (isHighlightStrand ? 1.45 : 0.95) * (0.75 + 0.6 * depthFade) * (width / 720),
          });
        }
        prev = { x: px, y: py, z: z2 };
      }
    }

    // Painter's depth sort for clean 3D occlusion
    segments.sort((a, b) => a.z - b.z);

    ctx.lineCap = 'round';
    for (let i = 0; i < segments.length; i++) {
      const seg = segments[i];
      const g = Math.round(seg.lum * 255);
      ctx.strokeStyle = `rgb(${g},${g},${g})`;
      ctx.lineWidth = seg.w;
      ctx.beginPath();
      ctx.moveTo(seg.x1, seg.y1);
      ctx.lineTo(seg.x2, seg.y2);
      ctx.stroke();
    }

    // Inner organized core ring that materializes as mAP increases
    if (order > 0.18) {
      const ringAlpha = Math.min(1, (order - 0.18) / 0.65);
      const ringPts = 72;
      const rCore = R * 0.42;
      ctx.lineWidth = Math.max(1.5, 2.2 * (width / 720));
      for (let i = 0; i < ringPts; i++) {
        const a0 = (i / ringPts) * Math.PI * 2;
        const a1 = ((i + 1) / ringPts) * Math.PI * 2;
        const x0 = rCore * Math.cos(a0), y0 = rCore * Math.sin(a0), z0 = 0;
        const x1 = rCore * Math.cos(a1), y1 = rCore * Math.sin(a1), z1 = 0;
        const rx0 = x0 * cosY, rz0 = x0 * sinY, ry0 = y0 * cosX - rz0 * sinX, fz0 = y0 * sinX + rz0 * cosX;
        const rx1 = x1 * cosY, rz1 = x1 * sinY, ry1 = y1 * cosX - rz1 * sinX, fz1 = y1 * sinX + rz1 * cosX;
        const p0 = 3.2 / (3.2 - fz0 * 0.65);
        const p1 = 3.2 / (3.2 - fz1 * 0.65);
        const g = Math.round(235 * ringAlpha * Math.max(0.35, (fz0 + 1.5) / 2.6));
        ctx.strokeStyle = `rgb(${g},${g},${g})`;
        ctx.beginPath();
        ctx.moveTo(cx + rx0 * scale * p0, cy + ry0 * scale * p0);
        ctx.lineTo(cx + rx1 * scale * p1, cy + ry1 * scale * p1);
        ctx.stroke();
      }
    }

    return off;
  };
}

/**
 * Procedural 3D Genesis Layered Core (shaded sphere + crystalline rings) designed for
 * ITM Print Halftone & Grey Tiles — strong tonal hierarchy (light / mid / shadow).
 */
export function createGenesisCoreSource() {
  const off = document.createElement('canvas');
  const ctx = off.getContext('2d');

  return function renderFrame({ seconds, width, height }, metrics) {
    if (off.width !== width || off.height !== height) {
      off.width = width;
      off.height = height;
    }
    // Black ground (0 luminance = clean empty paper in PrintRenderer halftone/tiles; bright pixels = large ink dots)
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, width, height);

    const cx = width * 0.5;
    const cy = height * 0.5;
    const radius = Math.min(width, height) * 0.30;
    const { chaos, order, energy, done } = metrics;
    const t = done ? 12.0 : seconds * (0.32 + energy * 0.5);

    const rotY = t * 0.5;
    const rotX = 0.38 + 0.16 * Math.sin(t * 0.45);
    const cosY = Math.cos(rotY), sinY = Math.sin(rotY);
    const cosX = Math.cos(rotX), sinX = Math.sin(rotX);

    // 1. Shaded 3D core mass with deformation from Loss
    const latSteps = 28;
    const lonSteps = 44;
    const quads = [];

    function surfacePt(lat, lon) {
      const deform =
        chaos * 0.24 * (Math.sin(lat * 4 + t * 2.1) * Math.cos(lon * 3 - t * 1.5) + 0.45 * Math.sin(lon * 5 + lat * 3)) +
        order * 0.03 * Math.cos(lat * 10);
      const r = 1.0 + deform;
      const cl = Math.cos(lat), sl = Math.sin(lat);
      const x0 = r * cl * Math.cos(lon);
      const y0 = r * sl;
      const z0 = r * cl * Math.sin(lon);
      const x1 = x0 * cosY - z0 * sinY;
      const z1 = x0 * sinY + z0 * cosY;
      const y2 = y0 * cosX - z1 * sinX;
      const z2 = y0 * sinX + z1 * cosX;
      return { x: x1, y: y2, z: z2 };
    }

    for (let i = 0; i < latSteps; i++) {
      const lat0 = -Math.PI * 0.5 + (i / latSteps) * Math.PI;
      const lat1 = -Math.PI * 0.5 + ((i + 1) / latSteps) * Math.PI;
      for (let j = 0; j < lonSteps; j++) {
        const lon0 = (j / lonSteps) * Math.PI * 2;
        const lon1 = ((j + 1) / lonSteps) * Math.PI * 2;
        const p00 = surfacePt(lat0, lon0);
        const p10 = surfacePt(lat1, lon0);
        const p11 = surfacePt(lat1, lon1);
        const p01 = surfacePt(lat0, lon1);
        const zAvg = (p00.z + p10.z + p11.z + p01.z) * 0.25;
        if (zAvg < -0.15) continue;

        const ux = p10.x - p00.x, uy = p10.y - p00.y, uz = p10.z - p00.z;
        const vx = p01.x - p00.x, vy = p01.y - p00.y, vz = p01.z - p00.z;
        let nx = uy * vz - uz * vy;
        let ny = uz * vx - ux * vz;
        let nz = ux * vy - uy * vx;
        const nLen = Math.hypot(nx, ny, nz) || 1;
        nx /= nLen; ny /= nLen; nz /= nLen;
        if (nz < 0) { nx = -nx; ny = -ny; nz = -nz; }

        // Print-halftone shading: shadow side = dense ink (high signal 240), lit highlight = sparse dots (low signal 45)
        const lit = Math.max(0, -0.58 * nx - 0.55 * ny + 0.60 * nz);
        const rim = Math.pow(1 - Math.abs(nz), 2.0) * 0.25;
        const band = 0.08 * Math.sin(lat0 * 14) * order;
        const inkSignal = Math.max(28, Math.min(250, Math.round((0.92 - lit * 0.72 + rim + band) * 255)));

        quads.push({ z: zAvg, pts: [p00, p10, p11, p01], gray: inkSignal });
      }
    }

    quads.sort((a, b) => a.z - b.z);
    for (const q of quads) {
      ctx.fillStyle = `rgb(${q.gray},${q.gray},${q.gray})`;
      ctx.beginPath();
      q.pts.forEach((p, idx) => {
        const sx = cx + p.x * radius;
        const sy = cy + p.y * radius;
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.closePath();
      ctx.fill();
    }

    // 2. Orbital precision rings crystallizing around core as mAP grows (bright signal = crisp dark ink rings)
    const ringCount = 3;
    for (let k = 0; k < ringCount; k++) {
      const tilt = 0.35 + k * 0.42 - order * 0.12 * k;
      const rRing = radius * (1.32 + k * 0.13);
      const wobble = chaos * 0.14;
      const segs = 96;
      const sig = Math.round(145 + order * 100);
      ctx.strokeStyle = `rgb(${sig},${sig},${sig})`;
      ctx.lineWidth = Math.max(2.5, (4.2 - k * 0.6) * (width / 720));
      ctx.beginPath();
      for (let i = 0; i <= segs; i++) {
        const a = (i / segs) * Math.PI * 2;
        const rr = rRing * (1 + wobble * Math.sin(a * 4 + t * 2 + k));
        const x0 = rr * Math.cos(a);
        const y0 = rr * Math.sin(a) * Math.sin(tilt);
        const z0 = rr * Math.sin(a) * Math.cos(tilt);
        const x1 = x0 * Math.cos(rotY * 0.6 + k) - z0 * Math.sin(rotY * 0.6 + k);
        const y1 = y0 * Math.cos(0.3) - (x0 * Math.sin(rotY * 0.6 + k) + z0 * Math.cos(rotY * 0.6 + k)) * Math.sin(0.3);
        const sx = cx + x1;
        const sy = cy + y1;
        if (i === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      }
      ctx.stroke();
    }

    return off;
  };
}
