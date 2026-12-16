import { simulateMetrics } from '../sculpture_sim.mjs';
import { createArtwork, scenes } from './sculptures.mjs';

const epochs = 50;
const batchesPerEpoch = 191;
const total = epochs * batchesPerEpoch;
const secondsPerRun = 54;
const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
const percent = new Intl.NumberFormat('ru', { style: 'percent', maximumFractionDigits: 1 });
const decimal = new Intl.NumberFormat('ru', { minimumFractionDigits: 3, maximumFractionDigits: 3 });
const rate = new Intl.NumberFormat('ru', { minimumFractionDigits: 5, maximumFractionDigits: 5 });

/** The demonstration emits a batch sample and a separate, held validation sample. */
function metricFrameAt(cursor) {
  const step = Math.floor(clamp(cursor, 0, total));
  const validated = Math.floor(step / batchesPerEpoch);
  const train = simulateMetrics(1 + step * (epochs - 1) / total, epochs);
  const validation = validated ? simulateMetrics(validated, epochs) : null;
  return {
    step,
    epoch: Math.min(epochs, validated + 1),
    batch: step === total ? batchesPerEpoch : step % batchesPerEpoch + 1,
    validated,
    totalLoss: train.totalLoss,
    learningRate: train.lr,
    map50: validation?.map50 ?? null,
    complete: step === total,
  };
}

function parametersFor(frame, time) {
  return {
    growth: frame.step / total,
    order: clamp(((frame.map50 ?? .14) - .14) / .79, 0, 1),
    disturbance: clamp((frame.totalLoss - .75) / 4, 0, 1),
    time,
  };
}

const dom = Object.fromEntries([
  'renderer', 'scene-name', 'scene-description', 'sculpture', 'phase', 'growth',
  'epoch', 'batch', 'loss', 'map', 'lr', 'progress', 'play', 'play-label', 'play-icon', 'reset',
  'loss-trace', 'map-trace',
].map(id => [id, document.getElementById(id)]));
const nav = [...document.querySelectorAll('[data-direction]')];
const milestones = [...document.querySelectorAll('[data-seek]')];
const draw = createArtwork(dom.sculpture);
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
const params = new URLSearchParams(location.search);
const start = Math.round(total * .42);
let sceneKey = 'weave';
let running = false;
let cursor = start;
let motionTime = 0;
let velocity = 0;
let visible = true;
let screenActive = true;
let raf = 0;
let previous = null;
let lastFrame = -1;
let size = { width: 0, height: 0, dpr: 1 };

function trace(canvas, cursor, value, low, high, hue) {
  const x = canvas.getContext('2d');
  x.clearRect(0, 0, canvas.width, canvas.height);
  x.lineWidth = 1.3;
  x.strokeStyle = hue;
  x.beginPath();
  let started = false;
  function add(step) {
    const y = value(metricFrameAt(step));
    if (y === null) return;
    const px = 2 + (canvas.width - 4) * step / total;
    const py = 2 + (canvas.height - 4) * (1 - (y - low) / (high - low));
    if (!started) x.moveTo(px, py);
    else x.lineTo(px, py);
    started = true;
  }
  const stride = batchesPerEpoch;
  for (let step = 0; step < cursor; step += stride) add(step);
  add(cursor);
  x.stroke();
}

function update(frame, geometry, force) {
  if (frame.step !== lastFrame || force) {
    lastFrame = frame.step;
    dom.progress.value = frame.step;
    dom.progress.setAttribute('aria-valuetext', 'Эпоха ' + frame.epoch + ' из ' + epochs + ', батч ' + frame.batch);
    dom.epoch.textContent = frame.epoch + ' / ' + epochs;
    dom.batch.textContent = 'Батч ' + frame.batch + ' / ' + batchesPerEpoch;
    dom.loss.textContent = decimal.format(frame.totalLoss);
    dom.lr.textContent = rate.format(frame.learningRate);
    dom.map.textContent = frame.map50 === null ? '—' : percent.format(frame.map50);
    dom.map.title = frame.validated ? 'Валидация после эпохи ' + frame.validated : 'Ожидается первая валидация';
    if (sceneKey === 'lattice') {
      trace(dom['loss-trace'], frame.step, sample => sample.totalLoss, .65, 5.2, '#ba9de0');
      trace(dom['map-trace'], frame.step, sample => sample.map50, 0, 1, '#d5ed99');
    }
    const scene = scenes[sceneKey];
    const components = Math.ceil(geometry.growth * scene.count);
    dom.growth.textContent = scene.component + ' ' + components + ' / ' + scene.count;
    for (const button of milestones) {
      button.setAttribute('aria-pressed', String(Math.round(Number(button.dataset.seek) * total) === frame.step));
    }
  }
  let label = 'Просмотр · рост';
  if (frame.complete) label = velocity > .01 ? 'Обучение завершено · затухание' : 'Обучение завершено';
  else if (running) label = 'Обучение';
  else if (frame.step === 0) label = 'Старт · до валидации';
  else if (velocity > .01) label = 'Пауза · затухание';
  else if (frame.step !== start) label = 'На паузе';
  if (dom.phase.textContent !== label) dom.phase.textContent = label;
  dom['play-label'].textContent = running ? 'Пауза' : frame.complete ? 'Повторить' : frame.step ? 'Продолжить' : 'Запустить';
  dom['play-icon'].textContent = running ? 'Ⅱ' : '▶';
}

function paint(force = false) {
  const frame = metricFrameAt(cursor);
  const geometry = parametersFor(frame, reducedMotion.matches ? 0 : motionTime);
  update(frame, geometry, force);
  draw(sceneKey, geometry, size, force);
}

function requestFrame() {
  if (!raf && visible && screenActive && !document.hidden && (running || velocity > .01)) {
    raf = requestAnimationFrame(tick);
  }
}

function tick(now) {
  raf = 0;
  if (previous === null) previous = now - 34;
  const elapsed = (now - previous) / 1000;
  if (elapsed >= .032) {
    previous = now;
    const dt = Math.min(.15, elapsed);
    if (running) {
      cursor = Math.min(total, cursor + total * dt / secondsPerRun);
      if (cursor >= total) running = false;
    }
    const metrics = parametersFor(metricFrameAt(cursor), motionTime);
    const target = running && !reducedMotion.matches ? .42 + .95 * metrics.disturbance : 0;
    velocity += (target - velocity) * (1 - Math.exp(-dt * (running ? 3.8 : 3.1)));
    if (velocity < .01 && !running) velocity = 0;
    motionTime += dt * velocity;
    paint();
  }
  requestFrame();
  if (!raf) previous = null;
}

function suspend() {
  cancelAnimationFrame(raf);
  raf = 0;
  previous = null;
}

function seek(value) {
  running = false;
  velocity = 0;
  motionTime = 0;
  cursor = clamp(value, 0, total);
  suspend();
  paint(true);
}

function select(key) {
  sceneKey = Object.hasOwn(scenes, key) ? key : 'weave';
  const scene = scenes[sceneKey];
  document.documentElement.dataset.scene = sceneKey;
  document.title = scene.name + ' · Genesis / YOLO26n-PII';
  dom.renderer.textContent = scene.modeLabel;
  dom['scene-name'].textContent = scene.name;
  dom['scene-description'].textContent = scene.description;
  dom.sculpture.setAttribute('aria-label', scene.alt);
  for (const link of nav) {
    if (link.dataset.direction === sceneKey) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  resize();
}

function resize() {
  const { width, height } = dom.sculpture.getBoundingClientRect();
  const dpr = Math.min(2, devicePixelRatio || 1, 1900 / Math.max(1, width));
  size = { width, height, dpr };
  dom.sculpture.width = Math.round(width * dpr);
  dom.sculpture.height = Math.round(height * dpr);
  paint(true);
}

for (const link of nav) {
  link.addEventListener('click', event => {
    if (event.button || event.metaKey || event.altKey || event.ctrlKey || event.shiftKey) return;
    event.preventDefault();
    const next = link.dataset.direction;
    if (next === sceneKey) return;
    const url = new URL(location.href);
    url.searchParams.set('scene', next);
    history.pushState({}, '', url);
    select(next);
  });
}
window.addEventListener('popstate', () => select(new URLSearchParams(location.search).get('scene')));
dom.progress.addEventListener('input', () => seek(Number(dom.progress.value)));
for (const button of milestones) button.addEventListener('click', () => seek(Math.round(total * Number(button.dataset.seek))));
dom.reset.addEventListener('click', () => seek(0));
dom.play.addEventListener('click', () => {
  if (cursor >= total) seek(0);
  running = !running;
  paint();
  requestFrame();
});

const sizing = new ResizeObserver(resize);
const intersection = new IntersectionObserver(([entry]) => {
  visible = entry.isIntersecting;
  if (visible) requestFrame();
  else suspend();
});
document.addEventListener('visibilitychange', () => document.hidden ? suspend() : requestFrame());
reducedMotion.addEventListener('change', () => {
  if (reducedMotion.matches) velocity = 0;
  paint();
  requestFrame();
});
window.addEventListener('pagehide', () => {
  screenActive = false;
  suspend();
});
window.addEventListener('pageshow', () => {
  screenActive = true;
  requestFrame();
});
select(params.get('scene'));
sizing.observe(dom.sculpture);
intersection.observe(dom.sculpture);
