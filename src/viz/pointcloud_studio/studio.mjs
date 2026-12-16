import { createScene, createTimeline, FPS, loadTrainingRun } from './timelapse_scene.mjs';

const params = new URLSearchParams(location.search);
const byId = id => document.getElementById(id);
const canvas = byId('scene');
const loading = byId('loading');

const stageParam = params.get('stage');
const initialStageMode = ['full', 'stage1', 'stage2', 'stage3'].includes(stageParam) ? stageParam : 'full';

try {
  startStudio(await loadTrainingRun(initialStageMode), initialStageMode);
  loading.hidden = true;
} catch (error) {
  loading.dataset.error = '';
  loading.textContent = `Не удалось открыть таймлапс. ${error.message}`;
  console.error(error);
}

function startStudio(run, stageMode = 'full') {
  const capture = params.get('capture') === '1';
  const offline = capture && params.get('render') === '1';
  const controls = byId('controls');
  const slider = byId('epoch');
  const epochLabel = byId('epoch-label');
  const play = byId('play');
  const playLabel = byId('play-label');
  const speedSelect = byId('speed');
  const stageSelect = byId('stage-mode');
  const record = byId('record');
  const status = byId('record-status');
  const captureLink = byId('capture-link');
  const total = run.epochs.length;
  let speed = Number(params.get('speed'));
  if (![0.55, 1, 2, 5].includes(speed)) speed = stageMode === 'full' ? 5 : 1;
  speedSelect.value = String(speed);
  if (stageSelect) stageSelect.value = stageMode;
  slider.max = String(total);

  run.userAngles = { yaw: 0, pitch: 0 };
  const render = createScene(canvas, run);
  let timeline = createTimeline(total, speed);
  const appStart = performance.now();
  let timelineSeconds = 0;
  let lastSeconds = -1;
  let lastEpoch = 0;
  let isPlaying = false;
  let playbackAnchorTime = performance.now();
  let scheduledFrame = 0;
  let recording = null;
  const epoch = Number(params.get('epoch'));
  if (Number.isFinite(epoch) && epoch > 1) timelineSeconds = timeline.timeAtEpoch(Math.min(total, epoch));

  // Interactive 3D mouse/touch dragging
  let isDragging = false;
  let dragStartX = 0;
  let dragStartY = 0;
  let startYaw = 0;
  let startPitch = 0;

  canvas.addEventListener('pointerdown', e => {
    const rect = canvas.getBoundingClientRect();
    const scaleX = 1920 / rect.width;
    const scaleY = 1080 / rect.height;
    const cx = (e.clientX - rect.left) * scaleX;
    const cy = (e.clientY - rect.top) * scaleY;
    if (cx >= 56 && cx <= 1168 && cy >= 144 && cy <= 984) {
      isDragging = true;
      dragStartX = e.clientX;
      dragStartY = e.clientY;
      startYaw = run.userAngles.yaw;
      startPitch = run.userAngles.pitch;
      canvas.setPointerCapture(e.pointerId);
      canvas.style.cursor = 'grabbing';
    }
  });

  canvas.addEventListener('pointermove', e => {
    const rect = canvas.getBoundingClientRect();
    const scaleX = 1920 / rect.width;
    const scaleY = 1080 / rect.height;
    const cx = (e.clientX - rect.left) * scaleX;
    const cy = (e.clientY - rect.top) * scaleY;
    if (!isDragging) {
      canvas.style.cursor = (cx >= 56 && cx <= 1168 && cy >= 144 && cy <= 984) ? 'grab' : 'default';
      return;
    }
    const dx = e.clientX - dragStartX;
    const dy = e.clientY - dragStartY;
    run.userAngles.yaw = startYaw + dx * 0.005;
    run.userAngles.pitch = Math.max(-0.65, Math.min(0.65, startPitch + dy * 0.005));
  });

  const stopDrag = e => {
    if (isDragging) {
      isDragging = false;
      canvas.style.cursor = 'grab';
      try { canvas.releasePointerCapture(e.pointerId); } catch (_) {}
    }
  };
  canvas.addEventListener('pointerup', stopDrag);
  canvas.addEventListener('pointercancel', stopDrag);

  function paint(force = false, realTimeSeconds = null) {
    const timeSec = realTimeSeconds !== null ? realTimeSeconds : (performance.now() - appStart) / 1000;
    const row = render(timeline.progressAt(timelineSeconds), timeSec);
    if (lastEpoch !== row.epoch) {
      slider.value = String(row.epoch);
      epochLabel.value = `${String(row.epoch).padStart(2, '0')} / ${total}`;
      lastEpoch = row.epoch;
    }
    lastSeconds = timelineSeconds;
  }

  function updateControls() {
    play.dataset.playing = String(isPlaying);
    playLabel.textContent = isPlaying ? 'Пауза' : 'Пуск';
    controls.querySelectorAll('button:not(#record), select, input').forEach(control => {
      control.disabled = recording !== null;
    });
    captureLink.hidden = recording !== null;
    record.dataset.recording = String(recording !== null);
    record.textContent = recording ? 'Остановить и сохранить' : 'Записать WebM';
    captureLink.href = '?' + new URLSearchParams({ capture: '1', speed, stage: stageMode });
  }

  function tick(now) {
    const realSeconds = (now - appStart) / 1000;
    if (isPlaying) {
      timelineSeconds = Math.min(timeline.duration, (now - playbackAnchorTime) / 1000);
      if (timelineSeconds >= timeline.duration) {
        pause();
        if (recording) finishRecording();
      }
    }
    paint(true, realSeconds);
    scheduledFrame = requestAnimationFrame(tick);
  }

  function resume() {
    if (isPlaying) return;
    if (timelineSeconds >= timeline.duration) timelineSeconds = 0;
    playbackAnchorTime = performance.now() - timelineSeconds * 1000;
    isPlaying = true;
    updateControls();
  }

  function pause() {
    isPlaying = false;
    updateControls();
  }

  function seek(nextSeconds) {
    pause();
    timelineSeconds = Math.max(0, Math.min(timeline.duration, nextSeconds));
    lastEpoch = 0;
  }

  function startRecording() {
    let stream;
    try {
      const mimeType = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8']
        .find(type => window.MediaRecorder?.isTypeSupported(type));
      if (!mimeType || typeof canvas.captureStream !== 'function') {
        throw new Error('В этом браузере запись WebM недоступна.');
      }
      stream = canvas.captureStream(FPS);
      const recorder = new MediaRecorder(stream, { mimeType, videoBitsPerSecond: 12_000_000 });
      const chunks = [];
      const filename = 'yolo26n_pii_timelapse.webm';
      let failed = false;
      recorder.addEventListener('dataavailable', event => {
        if (event.data.size > 0) chunks.push(event.data);
      });
      recorder.addEventListener('error', () => {
        failed = true;
        status.textContent = 'Запись прервалась. Попробуйте ещё раз.';
      });
      recorder.addEventListener('stop', () => {
        stream.getTracks().forEach(track => track.stop());
        recording = null;
        pause();
        if (failed) return;
        if (chunks.length === 0) {
          status.textContent = 'Браузер не сохранил ни одного кадра. Запустите запись ещё раз.';
          return;
        }
        const url = URL.createObjectURL(new Blob(chunks, { type: mimeType }));
        const link = document.createElement('a');
        link.href = url;
        link.download = filename;
        link.click();
        setTimeout(() => URL.revokeObjectURL(url), 30_000);
        status.textContent = 'WebM сохранён в загрузки браузера.';
      });
      seek(0);
      recorder.start();
      recording = recorder;
      // Submit a fresh frame after the recorder starts, including when already at epoch 1.
      paint(true);
      status.textContent = 'Идёт запись с первой эпохи. Держите вкладку открытой.';
      resume();
    } catch (error) {
      stream?.getTracks().forEach(track => track.stop());
      recording = null;
      pause();
      status.textContent = error.message;
    }
  }

  function finishRecording() {
    if (recording?.state === 'recording') {
      pause();
      recording.stop();
    }
  }

  slider.addEventListener('input', () => {
    const selectedEpoch = Number(slider.value);
    lastEpoch = 0;
    seek(timeline.timeAtEpoch(selectedEpoch));
  });
  byId('first').addEventListener('click', () => seek(0));
  byId('last').addEventListener('click', () => seek(timeline.duration));
  play.addEventListener('click', () => isPlaying ? pause() : resume());
  if (stageSelect) {
    stageSelect.addEventListener('change', () => {
      const next = new URLSearchParams(location.search);
      next.set('stage', stageSelect.value);
      next.delete('epoch');
      location.search = next.toString();
    });
  }
  speedSelect.addEventListener('change', () => {
    const progress = timeline.progressAt(timelineSeconds);
    speed = Number(speedSelect.value);
    timeline = createTimeline(total, speed);
    timelineSeconds = progress >= 1 ? timeline.duration :
      timeline.timeAtEpoch(1 + progress * (total - 1));
    if (isPlaying) playbackAnchorTime = performance.now() - timelineSeconds * 1000;
    updateControls();
  });
  record.addEventListener('click', () => recording ? finishRecording() : startRecording());
  window.addEventListener('pagehide', () => finishRecording());

  paint();
  controls.disabled = false;
  updateControls();

  if (offline) {
    window.timelapse = {
      fps: FPS,
      frameCount: timeline.frameCount,
      renderFrames(start, count) {
        return Array.from({ length: count }, (_, offset) => {
          timelineSeconds = (start + offset) / FPS;
          paint(true, timelineSeconds);
          return canvas.toDataURL('image/png').split(',')[1];
        });
      },
    };
  } else {
    scheduledFrame = requestAnimationFrame(tick);
    if (params.get('static') !== '1' && !matchMedia('(prefers-reduced-motion: reduce)').matches) {
      resume();
    }
  }
}
