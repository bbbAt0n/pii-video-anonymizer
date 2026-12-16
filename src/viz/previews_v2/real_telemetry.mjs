// Loads REAL measured CP-2 training telemetry (50 epochs of YOLO26n-PII) and interpolates smoothly.

export async function loadRealTelemetry(url = './data/yolo26n_pii_telemetry.jsonl') {
  const txt = await fetch(url).then(r => r.text());
  const epochs = [];
  for (const line of txt.split('\n')) {
    const s = line.trim();
    if (!s) continue;
    const obj = JSON.parse(s);
    if (obj.type === 'epoch') epochs.push(obj);
  }
  epochs.sort((a, b) => a.epoch - b.epoch);
  return epochs;
}

export function sampleEpoch(epochs, epochFloat) {
  const maxEp = epochs.length;
  const ef = Math.max(1, Math.min(maxEp, epochFloat));
  const i0 = Math.min(maxEp - 1, Math.floor(ef) - 1);
  const i1 = Math.min(maxEp - 1, i0 + 1);
  const alpha = ef - Math.floor(ef);

  const a = epochs[i0];
  const b = epochs[i1];
  const lerp = (k) => a[k] + (b[k] - a[k]) * alpha;

  const map50 = lerp('map50');
  const map50_95 = lerp('map50_95');
  const precision = lerp('precision');
  const recall = lerp('recall');
  const valBox = lerp('val_box_loss');
  const valCls = lerp('val_cls_loss');
  const trainTotal = lerp('train_total_loss');
  const valTotal = lerp('val_total_loss');
  const lr = lerp('lr');
  const tSec = lerp('t_sec');

  // Normalized knowledge growth signals (0 at epoch 1 pretrained base -> 1 at epoch 50 peak)
  const progress = (ef - 1) / Math.max(1, maxEp - 1);
  const knowledge = Math.max(0, Math.min(1, (map50_95 - 0.39) / 0.215));
  const clsGain = Math.max(0, Math.min(1, (2.83 - valCls) / (2.83 - 0.60)));
  const locGain = Math.max(0, Math.min(1, (1.81 - valBox) / (1.81 - 1.30)));
  const done = ef >= maxEp - 0.01;

  let phase = 'Базовый каркас предобученной YOLO26n';
  if (done) phase = 'Дообучение завершено · знания зафиксированы';
  else if (ef >= 36) phase = 'Кристаллизация точности (Cosine Decay)';
  else if (ef >= 16) phase = 'Наращивание признаков face и license_plate';
  else if (ef >= 4) phase = 'Адаптация классификатора под ПДн';

  return {
    epoch: Math.round(ef),
    epochFloat: ef,
    totalEpochs: maxEp,
    progress,
    knowledge,
    clsGain,
    locGain,
    map50,
    map50_95,
    precision,
    recall,
    valBox,
    valCls,
    trainTotal,
    valTotal,
    lr,
    tSec,
    done,
    phase,
  };
}
