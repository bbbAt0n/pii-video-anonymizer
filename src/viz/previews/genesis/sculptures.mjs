import '../engine/signal-map/raster.mjs';
import '../engine/print-satellite/sampling.mjs';
import '../engine/print-satellite/renderers.mjs';

const TAU = Math.PI * 2;
const clamp = value => Math.max(0, Math.min(1, value));
const reveal = (growth, index, count) => clamp(growth * count - index);
const gray = value => 'rgb(' + [value, value, value].join(',') + ')';

export const scenes = {
  weave: {
    name: 'Переплетение',
    mode: 'braille',
    modeLabel: 'Braille',
    description: 'Новые нити нарастают вокруг исходного контура. По мере роста mAP между ними появляются связи.',
    alt: 'Плоский плетёный контур из тонких точечных линий и поперечных связей',
    component: 'Нити',
    count: 14,
    bg: '#111c30',
    ink: '#a5ccff',
  },
  strata: {
    name: 'Поле отклика',
    mode: 'halftone',
    modeLabel: 'Halftone',
    description: 'Вокруг первого пятна появляются новые контуры. Рост mAP уплотняет зоны отклика на карте.',
    alt: 'Двумерный атлас отклика с концентрическими изолиниями и точечным растром',
    component: 'Контуры',
    count: 7,
    bg: '#edf3ef',
    ink: '#1e514c',
  },
  lattice: {
    name: 'Матрица',
    mode: 'tiles',
    modeLabel: 'Grey Tiles',
    description: 'Из двух полос вырастают группы признаков. С ростом mAP они образуют более цельный рисунок.',
    alt: 'Плоская матрица из двух полос, каждая расширяется группами сиреневых ячеек',
    component: 'Столбцы',
    count: 50,
    bg: '#211c2a',
    ink: '#d8b4ee',
  },
};

function curve(x, getPoint, segments) {
  x.beginPath();
  for (let index = 0; index <= segments; index++) {
    const [px, py] = getPoint(index / segments);
    if (index === 0) x.moveTo(px, py);
    else x.lineTo(px, py);
  }
}

function circle(ctx, x, y, radius) {
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, TAU);
  ctx.fill();
}

function weavePoint(t, band, lane, state) {
  const envelope = Math.sin(Math.PI * t) ** .57;
  const wave = Math.sin(TAU * t);
  const drift = state.disturbance * envelope *
    (Math.sin(t * 19 + state.time * 2.2 + lane * 3) * 6 +
     Math.cos(t * 31 - state.time * 1.7 + band) * 2.4);
  const crossing = 117 * band * wave * envelope;
  const spread = lane * 51 * envelope * (.53 + Math.abs(wave) * .47);
  return [52 + t * 616, 213 + 24 * Math.sin(TAU * t - .35) + crossing + spread + drift];
}

function weave(ctx, state) {
  ctx.lineCap = 'round';
  ctx.lineWidth = 1.75;
  ctx.strokeStyle = gray(183);
  curve(ctx, t => weavePoint(t, 0, 0, state), 112);
  ctx.stroke();

  const lanes = [0, -.33, .33, -.67, .67, -1, 1];
  for (let index = 0; index < scenes.weave.count; index++) {
    const amount = reveal(state.growth, index, scenes.weave.count);
    if (amount <= 0) break;
    const band = index % 2 ? -1 : 1;
    const lane = lanes[Math.floor(index / 2)];
    const entry = band > 0 ? 0 : 1;
    ctx.lineWidth = lane === 0 ? 2.4 : 1.25;
    ctx.strokeStyle = gray(index < 4 ? 242 : 148 + (index * 47 % 85));
    curve(ctx, t => weavePoint(entry + band * t * amount, band, lane, state), 112);
    ctx.stroke();
  }

  // Each bright cross-stitch sits where finished strands already exist.
  const reaches = [0, .12, .33, .33, .67, .67, 1, 1];
  const reach = reaches[Math.floor(state.growth * 7)];
  const ties = Math.floor(state.order * 12);
  for (let index = 0; index < ties && reach > 0; index++) {
    const band = index % 2 ? -1 : 1;
    const t = [.26, .73, .33, .65, .19, .81][Math.floor(index / 2)];
    ctx.strokeStyle = gray(122);
    ctx.lineWidth = 1.3;
    curve(ctx, u => weavePoint(t + (u - .5) * .045, band, (u * 2 - 1) * reach, state), 24);
    ctx.stroke();
    ctx.fillStyle = '#fff';
    for (const lane of [-reach, 0, reach]) {
      const [x, y] = weavePoint(t + lane / reach * .0225, band, lane, state);
      circle(ctx, x, y, lane === 0 ? 3.2 : 2.2);
    }
  }

  ctx.fillStyle = '#fff';
  for (const [x, y] of [weavePoint(0, 0, 0, state), weavePoint(1, 0, 0, state)]) {
    circle(ctx, x, y, 4);
  }
}

function contour(ctx, surface, state, r) {
  curve(ctx, t => {
    const theta = t * TAU;
    const grain = .105 * Math.cos(3 * theta + surface.phase) +
      .108 * Math.sin(2 * theta + surface.phase) + .063 * Math.sin(5 * theta - r * 2.8) +
      .036 * Math.cos(8 * theta + surface.phase + r);
    const fluctuation = state.disturbance * .019 * Math.sin(theta * 6 - state.time * 1.65 + surface.phase);
    const radius = r * (1 + grain + fluctuation);
    return [surface.x + Math.cos(theta) * surface.rx * radius,
      surface.y + Math.sin(theta) * surface.ry * radius];
  }, 104);
  ctx.closePath();
}

const islands = [
  { x: 319, y: 220, rx: 233, ry: 159, phase: .4, start: 0 },
  { x: 569, y: 274, rx: 62, ry: 43, phase: 1.1, start: .26 },
  { x: 161, y: 78, rx: 44, ry: 33, phase: 2.7, start: .5 },
];

function strata(ctx, state) {
  const maximum = 2 + scenes.strata.count;
  // Growing radii and light separation make each new contour readable at a glance.
  for (const island of [...islands].reverse()) {
    const gain = clamp((state.growth - island.start) / (1 - island.start));
    if (island.start && gain <= 0) continue;
    const growth = gain * (island.start ? 4 : maximum - 2);
    const layers = 2 + Math.ceil(growth);
    const scale = island.start ? .25 + gain * .75 : .97;
    for (let i = layers - 1; i >= 0; i--) {
      const age = i < 2 ? 1 : clamp(growth - (i - 2));
      const level = i + age - 1;
      const radius = (.202 + level * (island.start ? .153 : .101)) * scale;
      const fill = Math.round(i <= 2 ? (12 + state.order * 44) : (i % 2 ? 5 : 13));
      ctx.fillStyle = gray(fill);
      ctx.strokeStyle = gray(Math.round((i % 3 === 0 ? 252 : 189) * age));
      ctx.lineWidth = i % 3 === 0 ? 6.8 : 4.7;
      contour(ctx, island, state, radius);
      ctx.fill();
      ctx.stroke();
    }
    const deep = Math.round(132 + state.order * 108);
    ctx.fillStyle = gray(deep);
    contour(ctx, island, state, .105 * scale);
    ctx.fill();
    if (state.order > .2) {
      ctx.strokeStyle = gray(230);
      ctx.lineWidth = 2;
      contour(ctx, island, state, .069 * scale);
      ctx.stroke();
    }
  }
}

function matrixStrength(column, row, state) {
  const distance = Math.abs(column);
  const x = column / 26;
  const growth = distance / 26;
  const wing = .5 + .5 * Math.sin(row * .62 + (column < 0 ? -.8 : .6));
  const curve = Math.sin(x * Math.PI) * 3;
  const laneA = 12 - 4 * growth + curve;
  const laneB = 25 + 5 * growth + curve * .67;
  const bandA = Math.max(0, 1 - Math.abs(row - laneA) / (2.25 + wing * (2.3 + growth * 2.7)));
  const bandB = Math.max(0, 1 - Math.abs(row - laneB) / (2.2 + wing * (2.4 + growth * 3.1)));
  const link = row >= 14 && row <= 25 && distance % 7 < 2 && state.order > .28 ? .31 * state.order : 0;
  const response = Math.max(bandA, bandB, link);
  const jitter = state.disturbance * .18 * Math.sin(column * 2.9 + row * 1.8 - state.time * 2.5);
  const pulse = Math.sin(column * 1.74 + row * 1.25) * Math.cos(row * 2.9 - column * .62);
  const hatching = pulse > .13 && response > .38 ? .14 : 0;
  const sample = response * (.60 + state.order * .43) + jitter * response - hatching;
  return clamp(sample);
}

function lattice(ctx, state) {
  const steps = scenes.lattice.count;
  // The two seed rows provide a continuous baseline. Columns accumulate symmetrically.
  for (const row of [12, 25]) {
    ctx.fillStyle = gray(46);
    ctx.fillRect(112, 56 + row * 8, 496, 8);
    ctx.fillStyle = gray(203);
    ctx.fillRect(352, 48 + row * 8, 16, 24);
  }
  for (let i = 0; i < steps; i++) {
    const amount = reveal(state.growth, i, steps);
    if (amount <= 0) break;
    const column = (i % 2 ? -1 : 1) * (Math.floor(i / 2) + 1);
    const left = 352 + column * 8;
    for (let row = 3; row < 38; row++) {
      const strength = matrixStrength(column, row, state);
      if (strength < .12) continue;
      ctx.fillStyle = gray(Math.round(strength * amount * 255));
      ctx.fillRect(left, 56 + row * 8, 8, 8);
    }
    if (state.order > .36 && i % 8 === 0) {
      const y = column > 0 ? 112 : 312;
      ctx.fillStyle = gray(Math.round(amount * 178));
      ctx.fillRect(left, y, 8, 8);
      if (column % 3 === 0) ctx.fillRect(left, y - 8, 8, 8);
    }
  }
}

const artists = { weave, strata, lattice };
const width = 720;
const height = 416;

function rasterCanvas() {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

export function createArtwork(canvas) {
  const source = rasterCanvas();
  const raster = rasterCanvas();
  const sourceContext = source.getContext('2d', { willReadFrequently: true });
  const output = canvas.getContext('2d');
  const signal = window.SignalRaster.create();
  const print = window.PrintRenderer.create();
  print.canvas.width = width;
  print.canvas.height = height;
  let frame = 0;
  let lastKey = null;

  return function draw(key, parameters, size, force) {
    if (size.width < 2 || size.height < 2) return;
    const scene = scenes[key];
    if (force || key !== lastKey) {
      window.SignalRaster.reset(signal);
      print.key = '';
      lastKey = key;
    }
    sourceContext.fillStyle = '#000';
    sourceContext.fillRect(0, 0, width, height);
    artists[key](sourceContext, parameters);

    const palette = { bg: scene.bg, fg: scene.ink };
    if (scene.mode === 'braille') {
      window.SignalRaster.draw(source, raster, palette, scene.mode, ++frame, signal);
    } else {
      const image = window.PrintSampling.prepare(source, { brightness: 0, contrast: 1.1 });
      window.PrintRenderer.draw(image, scene.mode, palette, raster, print);
    }
    output.setTransform(size.dpr, 0, 0, size.dpr, 0, 0);
    output.fillStyle = scene.bg;
    output.fillRect(0, 0, size.width, size.height);

    // The same framed field fits on a wide monitor and a phone without a crop.
    const availableWidth = size.width - (size.width < 600 ? 14 : 88);
    const scale = Math.min(availableWidth / width, (size.height - 39) / height);
    const artworkWidth = width * scale;
    const artworkHeight = height * scale;
    output.imageSmoothingEnabled = scene.mode !== 'tiles' || scale < .8;
    output.drawImage(raster, (size.width - artworkWidth) / 2, (size.height - artworkHeight - 24) / 2,
      artworkWidth, artworkHeight);
  };
}

