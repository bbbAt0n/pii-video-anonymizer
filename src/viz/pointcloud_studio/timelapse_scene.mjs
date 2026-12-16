import { buildPulseCortex, createCortexCamera, createPulseSampler, renderPulseCortex } from './pointcloud_engine.mjs';

export const WIDTH = 1920;
export const HEIGHT = 1080;
export const GROWTH_WIDTH = 1112;
export const GROWTH_HEIGHT = 840;
export const FPS = 60;
export const INTRO_SECONDS = 1.5;
export const FINAL_SECONDS = 4;

const paper = '#edf0ed';
const ink = '#202630';
const muted = '#4e5d68';
const subtle = '#96a4ac';
const divider = '#b8c4c6';
const stage = '#dce5e5';
const activeBand = 'rgba(208, 219, 221, 0.50)';

const colors = {
  face: '#8B5CF6',
  plate: '#0D9488',
  pulse: '#344fc4',
  pulseFill: 'rgba(52, 79, 196, 0.08)',
  plateFill: 'rgba(13, 148, 136, 0.08)',
};

export const number = value => value.toFixed(3);
const pad = value => String(value).padStart(2, '0');
export const formatDuration = seconds => {
  const total = Math.max(0, Math.floor(seconds));
  const mins = Math.floor(total / 60);
  const secs = total % 60;
  return `${mins} мин ${pad(secs)} с`;
};

async function readFile(filename) {
  const candidateUrls = [
    new URL(`./data/${filename}`, import.meta.url),
    new URL(`./${filename}`, import.meta.url),
    new URL(`../../../benchmarks/training/${filename}`, import.meta.url),
  ];
  for (const url of candidateUrls) {
    try {
      const response = await fetch(url);
      if (response.ok) return response;
    } catch (_) {}
  }
  throw new Error(`Файл ${filename} недоступен (HTTP 404).`);
}

async function readOptionalFile(filename) {
  try {
    return await readFile(filename);
  } catch (_) {
    return null;
  }
}

function parseTrainingCsv(csv, stageMeta, epochOffset = 0, timeOffset = 0) {
  // Ultralytics writes a numeric CSV with unquoted headers and values.
  const [header, ...lines] = csv.trim().split(/\r?\n/);
  const columns = header.split(',').map(value => value.trim());
  const fields = {
    epoch: 'epoch', seconds: 'time', map50: 'metrics/mAP50(B)',
    map95: 'metrics/mAP50-95(B)', precision: 'metrics/precision(B)', recall: 'metrics/recall(B)',
    cls: 'val/cls_loss', box: 'val/box_loss', l1: 'val/l1_loss', lr: 'lr/pg0',
  };
  const indexes = Object.entries(fields).map(([field, column]) => [field, columns.indexOf(column)]);
  const stageTotal = lines.length;
  return lines.map((line, index) => {
    const cells = line.split(',').map(cell => cell.trim());
    const row = Object.fromEntries(indexes.map(([field, position]) => [
      field, cells[position] ? Number(cells[position]) : NaN,
    ]));
    if (row.epoch !== index + 1 || !Object.values(row).every(Number.isFinite)) {
      throw new Error(`Некорректная телеметрия в строке ${index + 2} CSV (${stageMeta.short}).`);
    }
    const sum = row.precision + row.recall;
    row.f1 = sum === 0 ? 0 : 2 * row.precision * row.recall / sum;
    row.stageEpoch = row.epoch;
    row.stageTotal = stageTotal;
    row.stageIndex = stageMeta.index;
    row.stageTitle = stageMeta.title;
    row.stageStepLabel = stageMeta.stepLabel;
    row.stageSpec = stageMeta.spec;
    row.stageShort = stageMeta.short;
    row.epoch = epochOffset + row.epoch;
    row.seconds = timeOffset + row.seconds;
    return row;
  });
}

const STAGES = [
  {
    index: 1,
    csv: 'yolo26n_pii_results.csv',
    title: 'YOLO26n-PII',
    stepLabel: 'Базовая',
    spec: '640px · 3049 кадров',
    short: 'S1',
  },
  {
    index: 2,
    csv: 'yolo26s_pii_960_night_results.csv',
    title: 'YOLO26s-PII',
    stepLabel: 'Ночь+Смаз',
    spec: '960px · Night+Blur',
    short: 'S2',
  },
  {
    index: 3,
    csv: 'yolo26s_pii_v2_distill_results.csv',
    title: 'YOLO26s-PII v2',
    stepLabel: 'CCTV Distill',
    spec: '960px · 4327 кадров',
    short: 'S3',
  },
];

export async function loadTrainingRun(mode = 'full') {
  const [csv1, summary1] = await Promise.all([
    readFile(STAGES[0].csv).then(r => r.text()),
    readFile('cp2_summary.json').then(r => r.json()),
  ]);

  const baseTest = summary1.yolo26n_pii;
  const baseTestMetrics = [
    baseTest?.test_overall?.map50,
    baseTest?.test_per_class?.face?.map50,
    baseTest?.test_per_class?.license_plate?.map50,
  ];

  if (mode === 'stage1') {
    const epochs = parseTrainingCsv(csv1, STAGES[0], 0, 0);
    if (epochs.length < 2 || !baseTestMetrics.every(Number.isFinite)) {
      throw new Error('В журнале отсутствуют эпохи или итоговые метрики.');
    }
    return { mode: 'stage1', epochs, testMetrics: baseTestMetrics, nightMetric: null, stageBoundaries: [] };
  }

  const [csv2Resp, csv3Resp, sum2Resp, sum3Resp] = await Promise.all([
    readOptionalFile(STAGES[1].csv),
    readOptionalFile(STAGES[2].csv),
    readOptionalFile('yolo26s_night_summary.json'),
    readOptionalFile('yolo26s_v2_distill_summary.json'),
  ]);
  const csv2 = csv2Resp ? await csv2Resp.text() : null;
  const csv3 = csv3Resp ? await csv3Resp.text() : null;
  const sum2 = sum2Resp ? await sum2Resp.json() : null;
  const sum3 = sum3Resp ? await sum3Resp.json() : null;

  if (mode === 'stage2' && csv2) {
    const epochs = parseTrainingCsv(csv2, STAGES[1], 0, 0);
    const t2 = sum2?.test_960;
    const testMetrics = [
      t2?.overall?.map50 ?? baseTestMetrics[0],
      t2?.per_class?.face?.map50 ?? baseTestMetrics[1],
      t2?.per_class?.license_plate?.map50 ?? baseTestMetrics[2],
    ];
    return { mode: 'stage2', epochs, testMetrics, nightMetric: null, stageBoundaries: [] };
  }

  if (mode === 'stage3' && csv3) {
    const epochs = parseTrainingCsv(csv3, STAGES[2], 0, 0);
    const t3 = sum3?.clean_test_960;
    const testMetrics = [
      t3?.overall?.map50 ?? baseTestMetrics[0],
      t3?.per_class?.face?.map50 ?? baseTestMetrics[1],
      t3?.per_class?.license_plate?.map50 ?? baseTestMetrics[2],
    ];
    const nightMetric = sum3?.night_blur_test_960?.overall?.map50 ?? null;
    return { mode: 'stage3', epochs, testMetrics, nightMetric, stageBoundaries: [] };
  }

  // Полная трёхэтапная эволюция (Этап 1 -> Этап 2 -> Этап 3)
  let epochs = parseTrainingCsv(csv1, STAGES[0], 0, 0);
  const stageBoundaries = [];
  if (csv2) {
    stageBoundaries.push({ index: epochs.length, label: 'S2 Night+Blur' });
    const prevSec = epochs.at(-1).seconds;
    epochs = epochs.concat(parseTrainingCsv(csv2, STAGES[1], epochs.length, prevSec));
  }
  if (csv3) {
    stageBoundaries.push({ index: epochs.length, label: 'S3 CCTV Distill' });
    const prevSec = epochs.at(-1).seconds;
    epochs = epochs.concat(parseTrainingCsv(csv3, STAGES[2], epochs.length, prevSec));
  }

  let testMetrics = baseTestMetrics;
  let nightMetric = null;
  if (csv3 && sum3?.clean_test_960) {
    const t3 = sum3.clean_test_960;
    testMetrics = [
      t3.overall?.map50,
      t3.per_class?.face?.map50,
      t3.per_class?.license_plate?.map50,
    ];
    nightMetric = sum3.night_blur_test_960?.overall?.map50 ?? null;
  } else if (csv2 && sum2?.test_960) {
    const t2 = sum2.test_960;
    testMetrics = [
      t2.overall?.map50,
      t2.per_class?.face?.map50,
      t2.per_class?.license_plate?.map50,
    ];
  }

  if (epochs.length < 2 || !testMetrics.every(Number.isFinite)) {
    throw new Error('В журнале отсутствуют эпохи или итоговые метрики.');
  }
  return { mode: 'full', epochs, testMetrics, nightMetric, stageBoundaries };
}

export function createTimeline(totalEpochs, speed) {
  const trainingSeconds = (totalEpochs - 1) / speed;
  const finalStart = INTRO_SECONDS + trainingSeconds;
  return {
    finalStart,
    duration: finalStart + FINAL_SECONDS,
    frameCount: Math.round((finalStart + FINAL_SECONDS) * FPS),
    timeAtEpoch(epoch) {
      return INTRO_SECONDS + (epoch - 1) / speed;
    },
    progressAt(seconds) {
      return Math.max(0, Math.min(1, (seconds - INTRO_SECONDS) / trainingSeconds));
    },
  };
}

export function buildStageSegments(epochs, boundaries, plotX, plotRight, gap = 18) {
  const starts = [0, ...boundaries.map(b => b.index)];
  const rawSegments = starts.map((start, i) => {
    const end = (i + 1 < starts.length ? starts[i + 1] : epochs.length) - 1;
    const count = end - start + 1;
    return {
      stageIndex: epochs[start]?.stageIndex ?? i + 1,
      short: epochs[start]?.stageShort ?? `S${i + 1}`,
      start,
      end,
      count,
    };
  });
  const totalGap = gap * Math.max(0, rawSegments.length - 1);
  const usableWidth = Math.max(1, plotRight - plotX - totalGap);
  const totalSteps = rawSegments.reduce((acc, seg) => acc + Math.max(1, seg.count - 1), 0);

  let cursorX = plotX;
  return rawSegments.map((seg, i) => {
    const segSteps = Math.max(1, seg.count - 1);
    const width = i === rawSegments.length - 1
      ? Math.max(1, plotRight - cursorX)
      : usableWidth * (segSteps / totalSteps);
    const left = cursorX;
    const right = left + width;
    cursorX = right + gap;
    return { ...seg, left, right, width };
  });
}

function text(ctx, value, x, y, { size = 22, bold = false, color = ink, mono = false, align = 'left' } = {}) {
  ctx.font = `${bold ? 600 : 400} ${size}px ${mono ? 'Consolas, monospace' : '"Segoe UI", sans-serif'}`;
  ctx.fillStyle = color;
  ctx.textAlign = align;
  ctx.fillText(value, x, y);
}

function line(ctx, x1, y1, x2, y2, color = divider, width = 1) {
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
}

function dot(ctx, x, y, radius, color) {
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, Math.PI * 2);
  ctx.fill();
}

function legend(ctx, x, y, name, color) {
  ctx.fillStyle = color;
  ctx.fillRect(x, y - 12, 10, 10);
  text(ctx, name, x + 16, y, { size: 20 });
}

function metrics(ctx, x, y, width, items) {
  const step = width / items.length;
  for (const [index, [label, value, color]] of items.entries()) {
    const left = x + index * step;
    text(ctx, label, left, y, { size: 19, color: muted });
    text(ctx, value, left, y + 37, { size: items.length >= 4 ? 27 : 30, mono: true, bold: true, color });
  }
}

function drawStageStepper(ctx, activeStageIndex) {
  const steps = [
    { index: 1, code: '01', label: 'Базовая', x: 422 },
    { index: 2, code: '02', label: 'Ночь+Смаз', x: 590 },
    { index: 3, code: '03', label: 'CCTV Distill', x: 786 },
  ];
  for (const step of steps) {
    const isActive = step.index === activeStageIndex;
    const isDone = step.index < activeStageIndex;
    const dotColor = isActive ? colors.pulse : (isDone ? muted : '#bcc6cb');
    const codeColor = isActive ? colors.pulse : (isDone ? muted : subtle);
    const labelColor = isActive ? ink : (isDone ? muted : subtle);

    ctx.fillStyle = dotColor;
    ctx.fillRect(step.x, 70, 8, 8);
    text(ctx, step.code, step.x + 15, 81, { size: 18, mono: true, bold: isActive, color: codeColor });
    text(ctx, step.label, step.x + 44, 81, { size: 19, bold: isActive, color: labelColor });
  }
}

function chart(ctx, epochs, index, {
  y, title, field, ticks, color, fillColor, showEpochs, boundaries = [], final = false,
}) {
  const x = 1200;
  const width = 660;
  const plotX = x + 64;
  const plotRight = x + width - 6;
  const plotTop = y + 42;
  const plotBottom = y + 172;
  const top = ticks[0];
  const bottom = ticks.at(-1);
  const py = value => {
    const clamped = Math.max(bottom, Math.min(top, value));
    return plotBottom - (clamped - bottom) / (top - bottom) * (plotBottom - plotTop);
  };

  const multiStage = boundaries.length > 0;
  const segments = buildStageSegments(epochs, boundaries, plotX, plotRight, multiStage ? 18 : 0);
  const activeSegment = segments.find(seg => index >= seg.start && index <= seg.end) ?? segments.at(-1);

  const pxInSegment = (seg, i) => {
    if (seg.count <= 1) return seg.left;
    return seg.left + ((i - seg.start) / (seg.count - 1)) * seg.width;
  };

  text(ctx, title, x, y, { size: 22, bold: true });
  text(ctx, number(epochs[index][field]), x + width, y, { size: 25, mono: true, align: 'right' });

  // Soft highlight behind the currently active stage band (only in multi-stage mode)
  if (multiStage) {
    for (const seg of segments) {
      if (seg === activeSegment && !final) {
        ctx.fillStyle = activeBand;
        ctx.fillRect(seg.left - 4, plotTop - 4, seg.width + 8, plotBottom - plotTop + 8);
      }
      if (!showEpochs) {
        const isLit = final || seg === activeSegment;
        text(ctx, seg.short, (seg.left + seg.right) / 2, plotTop - 12, {
          size: 14, mono: true, bold: seg === activeSegment && !final, color: isLit ? ink : subtle, align: 'center',
        });
      }
    }
  }

  // Horizontal grid lines & Y ticks
  for (const tick of ticks) {
    const yy = py(tick);
    if (multiStage) {
      for (const seg of segments) {
        line(ctx, seg.left, yy, seg.right, yy);
      }
    } else {
      line(ctx, plotX, yy, plotRight, yy);
    }
    text(ctx, tick.toFixed(2), plotX - 10, yy + 6, { size: 18, mono: true, color: muted, align: 'right' });
  }

  // Draw each stage as its own clean disjoint curve (zero vertical cliff drops!)
  for (const seg of segments) {
    if (index < seg.start) continue;
    const segLast = Math.min(index, seg.end);
    const isCurrent = seg === activeSegment;
    const curveAlpha = (!multiStage || final || isCurrent) ? 1 : 0.52;

    ctx.save();
    ctx.globalAlpha = curveAlpha;

    // Subtle elevation fill under the curve
    if (fillColor && segLast > seg.start) {
      ctx.fillStyle = fillColor;
      ctx.beginPath();
      ctx.moveTo(pxInSegment(seg, seg.start), plotBottom);
      for (let i = seg.start; i <= segLast; i++) {
        ctx.lineTo(pxInSegment(seg, i), py(epochs[i][field]));
      }
      ctx.lineTo(pxInSegment(seg, segLast), plotBottom);
      ctx.closePath();
      ctx.fill();
    }

    // Crisp curve stroke
    ctx.strokeStyle = color;
    ctx.lineWidth = isCurrent || final ? 3 : 2.4;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(pxInSegment(seg, seg.start), py(epochs[seg.start][field]));
    for (let i = seg.start + 1; i <= segLast; i++) {
      ctx.lineTo(pxInSegment(seg, i), py(epochs[i][field]));
    }
    ctx.stroke();

    // Subtle terminal marker on completed prior stages
    if (!isCurrent && segLast === seg.end) {
      dot(ctx, pxInSegment(seg, segLast), py(epochs[segLast][field]), 3.5, color);
    }
    ctx.restore();
  }

  // Active cursor hairline & dot
  const cursorX = pxInSegment(activeSegment, index);
  const cursorY = py(epochs[index][field]);
  line(ctx, cursorX, plotTop - 5, cursorX, plotBottom + 5, color, 1);
  dot(ctx, cursorX, cursorY, 5, color);

  if (showEpochs) {
    if (multiStage) {
      for (const seg of segments) {
        const isLit = final || seg === activeSegment;
        text(ctx, `01–${pad(seg.count)}`, (seg.left + seg.right) / 2, plotBottom + 29, {
          size: 16, mono: true, color: isLit ? muted : subtle, align: 'center',
        });
      }
    } else {
      const seg = segments[0];
      const labeledEpochs = [1, Math.round(epochs.length / 2), epochs.length];
      for (const epoch of labeledEpochs) {
        text(ctx, pad(epoch), pxInSegment(seg, epoch - 1), plotBottom + 29, {
          size: 18, mono: true, color: muted, align: 'center',
        });
      }
    }
  }
}

export function createScene(canvas, run) {
  const ctx = canvas.getContext('2d', { alpha: false });
  const cortex = buildPulseCortex();
  const samplePulse = createPulseSampler(cortex);
  const project = createCortexCamera(cortex, GROWTH_WIDTH, GROWTH_HEIGHT);
  const { epochs, testMetrics, nightMetric = null, stageBoundaries = [] } = run;
  const multiStage = stageBoundaries.length > 0;

  const minMap50 = Math.min(...epochs.map(r => r.map50));
  const mapTicks = minMap50 < 0.78 ? [0.95, 0.83, 0.71] : [0.94, 0.87, 0.80];

  return function render(progress, seconds) {
    const index = Math.min(epochs.length - 1, Math.floor(progress * (epochs.length - 1) + 1e-8));
    const row = epochs[index];
    const final = index === epochs.length - 1;

    ctx.fillStyle = paper;
    ctx.fillRect(0, 0, WIDTH, HEIGHT);

    // Clean single-line architectural header
    text(ctx, row.stageTitle || 'YOLO26n-PII', 56, 82, { size: 36, mono: true, bold: true });
    if (multiStage) {
      drawStageStepper(ctx, row.stageIndex);
    }
    text(ctx, 'Время обучения', 1132, 82, { size: 20, color: muted });
    text(ctx, formatDuration(row.seconds), 1524, 84, { size: 25, mono: true, align: 'right' });
    text(ctx, 'Эпоха', 1598, 82, { size: 20, color: muted });
    text(ctx, `${pad(row.epoch)} / ${epochs.length}`, 1864, 84, {
      size: 27, mono: true, align: 'right',
    });

    // Full-width progress rail with subtle stage boundary ticks
    line(ctx, 56, 116, 1864, 116);
    if (multiStage) {
      for (const b of stageBoundaries) {
        const tx = 56 + 1808 * (b.index / Math.max(1, epochs.length - 1));
        line(ctx, tx, 112, tx, 120, '#8d9da6', 1.5);
      }
    }
    if (progress > 0) line(ctx, 56, 116, 56 + 1808 * progress, 116, colors.pulse, 2);

    // 3D Pulse Cortex viewport
    ctx.save();
    ctx.translate(56, 144);
    ctx.beginPath();
    ctx.rect(0, 0, GROWTH_WIDTH, GROWTH_HEIGHT);
    ctx.clip();
    renderPulseCortex({
      ctx, width: GROWTH_WIDTH, height: GROWTH_HEIGHT, cortex, project, frame: samplePulse(progress, seconds), seconds,
      colors: { ...colors, bg: stage, divider, ink },
      userAngles: run.userAngles,
    });
    ctx.restore();
    text(ctx, 'Схема дообучения', 80, 181, { size: 22, bold: true });
    if (multiStage) {
      const specLabel = `Этап ${row.stageIndex} · ${row.stageSpec} · ${pad(row.stageEpoch)}/${row.stageTotal}`;
      text(ctx, specLabel, 1144, 181, { size: 17, mono: true, color: muted, align: 'right' });
    }
    legend(ctx, 56, 1024, 'Предобученная сеть', ink);
    legend(ctx, 324, 1024, 'Лица', colors.face);
    legend(ctx, 456, 1024, 'Номера', colors.plate);
    line(ctx, 622, 1018, 640, 1018, colors.pulse, 2);
    text(ctx, 'Импульс', 650, 1024, { size: 20 });

    // Right validation & charts column
    text(ctx, 'Валидация', 1200, 181, { size: 27, bold: true });
    line(ctx, 1200, 203, 1864, 203);
    metrics(ctx, 1200, 243, 664, [
      ['mAP@50–95', number(row.map95)],
      ['Precision', number(row.precision)],
      ['Recall', number(row.recall)],
      ['F1', number(row.f1)],
    ]);
    line(ctx, 1200, 309, 1864, 309);
    chart(ctx, epochs, index, {
      y: 350, title: 'mAP@50', field: 'map50', ticks: mapTicks,
      color: colors.pulse, fillColor: colors.pulseFill, boundaries: stageBoundaries, final,
    });
    chart(ctx, epochs, index, {
      y: 580, title: 'Cls Loss', field: 'cls', ticks: [3, 1.75, 0.5],
      color: colors.plate, fillColor: colors.plateFill, showEpochs: true, boundaries: stageBoundaries, final,
    });

    line(ctx, 1200, 830, 1864, 830);
    text(ctx, final ? 'Тестовая выборка · mAP@50' : 'Потери и шаг обучения', 1200, 878, { size: 22, bold: true });
    const finalItems = [
      ['Общий', number(testMetrics[0])],
      ['Лица', number(testMetrics[1]), colors.face],
      ['Номера', number(testMetrics[2]), colors.plate],
    ];
    if (final && Number.isFinite(nightMetric)) {
      finalItems.push(['Ночь+Смаз', number(nightMetric), colors.pulse]);
    }
    metrics(ctx, 1200, 929, 664, final ? finalItems : [
      ['Box Loss', number(row.box)],
      ['L1 Loss', row.l1.toFixed(4)],
      ['Learning Rate', row.lr.toFixed(6)],
    ]);

    canvas.setAttribute('aria-label',
      `Эпоха ${row.epoch} из ${epochs.length} (${row.stageTitle}). Валидация mAP@50 ${number(row.map50)}, F1 ${number(row.f1)}.` +
      (final ? ` Итоговый тест mAP@50 ${number(testMetrics[0])}.` : ''));
    return row;
  };
}
