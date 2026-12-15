import * as ort from 'onnxruntime-web';
import type {
  AccidentTrigger,
  BoundingBox,
  DetectionStatusLevel,
  DetectorConfig,
  FrameInferenceResult,
  ModelStatus,
} from '../types/accident';

export const DEFAULT_ONNX_MODEL_URL =
  'https://huggingface.co/spaces/algojo7/deep-learning-model/resolve/main/best_fixed.onnx';

const CACHE_NAME = 'roadwatch-onnx-models-v1';
const MOTION_W = 160;
const MOTION_H = 90;

const COCO_CLASSES: Record<number, string> = {
  0: 'person',
  1: 'bicycle',
  2: 'car',
  3: 'motorcycle',
  4: 'airplane',
  5: 'bus',
  6: 'train',
  7: 'truck',
  8: 'boat',
  9: 'traffic light',
  10: 'fire hydrant',
  11: 'stop sign',
  12: 'parking meter',
  13: 'bench',
};

const VEHICLE_CLASS_IDS = new Set([1, 2, 3, 5, 7]);
const VEHICLE_LABELS = new Set(['bicycle', 'car', 'motorcycle', 'bus', 'truck']);

const NEGATIVE_TOKENS = ['non', 'no_', 'no-', 'normal', 'safe', 'negative', 'background'];
const POSITIVE_TOKENS = [
  'accident',
  'crash',
  'collision',
  'wreck',
  'kecelakaan',
  'tabrakan',
  'mild',
  'moderate',
  'severe',
  'minor',
  'major',
  'fatal',
  'ringan',
  'sedang',
  'berat',
];

function isPositiveAccidentClass(name: string): boolean {
  const lower = name.toLowerCase();
  return (
    POSITIVE_TOKENS.some((p) => lower.includes(p)) &&
    !NEGATIVE_TOKENS.some((n) => lower.includes(n))
  );
}

function isNegativeClass(name: string): boolean {
  const lower = name.toLowerCase();
  return NEGATIVE_TOKENS.some((n) => lower.includes(n));
}

function getSeverityColorHex(label: string): string {
  const lower = label.toLowerCase();
  if (['severe', 'fatal', 'major', 'berat'].some((k) => lower.includes(k))) {
    return '#EF4444';
  }
  if (['moderate', 'sedang'].some((k) => lower.includes(k))) {
    return '#F97316';
  }
  if (['mild', 'minor', 'ringan'].some((k) => lower.includes(k))) {
    return '#EAB308';
  }
  return '#EF4444';
}

function formatClassLabel(name: string): string {
  return name.charAt(0).toUpperCase() + name.slice(1);
}

function extractOnnxMetadata(buffer: ArrayBuffer): {
  names: Record<number, string>;
  inputSize: number;
} {
  const tailSize = Math.min(buffer.byteLength, 131072);
  const tailSlice = buffer.slice(buffer.byteLength - tailSize);
  const tailText = new TextDecoder('utf-8', { fatal: false }).decode(tailSlice);

  let names: Record<number, string> = { ...COCO_CLASSES };
  const namesMatch = tailText.match(/names[\s\S]{0,12}(\{[^}]+\})/);
  if (namesMatch && namesMatch[1]) {
    const dictBody = namesMatch[1];
    const parsed: Record<number, string> = {};
    const entryRegex = /(\d+)\s*:\s*['"]([^'"]+)['"]/g;
    let m: RegExpExecArray | null;
    while ((m = entryRegex.exec(dictBody)) !== null) {
      parsed[Number(m[1])] = m[2];
    }
    if (Object.keys(parsed).length > 0) {
      names = parsed;
    }
  }

  let inputSize = 640;
  const imgszMatch = tailText.match(/imgsz[\s\S]{0,8}\[(\d+)\s*,\s*(\d+)\]/);
  if (imgszMatch && imgszMatch[1]) {
    const parsedSize = Number(imgszMatch[1]);
    if (parsedSize >= 320 && parsedSize <= 1280) {
      inputSize = parsedSize;
    }
  }

  return { names, inputSize };
}

interface RawDetection {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  confidence: number;
  classId: number;
  label: string;
}

interface TrackedVehicle {
  trackId: number;
  label: string;
  classId: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  cx: number;
  cy: number;
  speedPxPerSec: number;
  prevSpeedPxPerSec: number;
  lastTimestampSec: number;
  missedFrames: number;
  confidence: number;
}

interface AccidentTrack {
  trackId: number;
  bboxXyxy: [number, number, number, number];
  className: string;
  confidence: number;
  classId: number;
  hits: number;
  missedFrames: number;
  staticFrames: number;
  motionValidated: boolean;
  confirmed: boolean;
  reason: string;
  involvedLabels: string[];
}

function computeIoU(
  a: { x1: number; y1: number; x2: number; y2: number },
  b: { x1: number; y1: number; x2: number; y2: number }
): number {
  const ix1 = Math.max(a.x1, b.x1);
  const iy1 = Math.max(a.y1, b.y1);
  const ix2 = Math.min(a.x2, b.x2);
  const iy2 = Math.min(a.y2, b.y2);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const areaA = Math.max(1, (a.x2 - a.x1) * (a.y2 - a.y1));
  const areaB = Math.max(1, (b.x2 - b.x1) * (b.y2 - b.y1));
  return inter / (areaA + areaB - inter);
}

function computeIoUArr(
  a: [number, number, number, number],
  b: [number, number, number, number]
): number {
  return computeIoU(
    { x1: a[0], y1: a[1], x2: a[2], y2: a[3] },
    { x1: b[0], y1: b[1], x2: b[2], y2: b[3] }
  );
}

function smoothBbox(
  prevBox: [number, number, number, number],
  newBox: [number, number, number, number],
  alpha: number
): [number, number, number, number] {
  return [
    Math.round((alpha * newBox[0] + (1 - alpha) * prevBox[0]) * 100) / 100,
    Math.round((alpha * newBox[1] + (1 - alpha) * prevBox[1]) * 100) / 100,
    Math.round((alpha * newBox[2] + (1 - alpha) * prevBox[2]) * 100) / 100,
    Math.round((alpha * newBox[3] + (1 - alpha) * prevBox[3]) * 100) / 100,
  ];
}

function nonMaxSuppression(detections: RawDetection[], iouThreshold = 0.45): RawDetection[] {
  const sorted = [...detections].sort((a, b) => b.confidence - a.confidence);
  const kept: RawDetection[] = [];

  for (const det of sorted) {
    let suppressed = false;
    for (const existing of kept) {
      if (det.classId === existing.classId && computeIoU(det, existing) > iouThreshold) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) {
      kept.push(det);
    }
  }
  return kept;
}

export class AccidentDetectorEngine {
  private session: ort.InferenceSession | null = null;
  private classNames: Record<number, string> = { ...COCO_CLASSES };
  private relevantClassIds: number[] = [];
  private inputSize = 640;
  private hasDirectAccidentClass = false;
  private modelName = 'best_fixed.onnx';
  private activeExecutionProvider: 'webgpu' | 'wasm' = 'wasm';
  private outputShapeStr = '[1,84,8400]';

  private prepCanvas: HTMLCanvasElement;
  private prepCtx: CanvasRenderingContext2D;
  private inputBuffer: Float32Array;

  private motionCanvas: HTMLCanvasElement;
  private motionCtx: CanvasRenderingContext2D;
  private motionHistory: Uint8Array[] = [];

  private vehicleTracks: TrackedVehicle[] = [];
  private nextVehicleTrackId = 1;
  private nextAccidentTrackId = 1;
  private activeAccidentTracks: AccidentTrack[] = [];
  private frameIndex = 0;
  private rejectedStaticCandidates = 0;
  private peakMotionScore = 0;

  constructor() {
    this.prepCanvas = document.createElement('canvas');
    this.prepCanvas.width = 640;
    this.prepCanvas.height = 640;
    const ctx = this.prepCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) {
      throw new Error('Failed to create 2D canvas for ONNX preprocessing.');
    }
    this.prepCtx = ctx;
    this.inputBuffer = new Float32Array(3 * 640 * 640);

    this.motionCanvas = document.createElement('canvas');
    this.motionCanvas.width = MOTION_W;
    this.motionCanvas.height = MOTION_H;
    const mCtx = this.motionCanvas.getContext('2d', { willReadFrequently: true });
    if (!mCtx) {
      throw new Error('Failed to create 2D motion canvas.');
    }
    this.motionCtx = mCtx;
  }

  public resetTracker(): void {
    this.vehicleTracks = [];
    this.nextVehicleTrackId = 1;
    this.nextAccidentTrackId = 1;
    this.activeAccidentTracks = [];
    this.motionHistory = [];
    this.frameIndex = 0;
    this.rejectedStaticCandidates = 0;
    this.peakMotionScore = 0;
  }

  public isReady(): boolean {
    return this.session !== null;
  }

  public async loadModelFromUrl(
    url: string,
    onStatus: (status: ModelStatus) => void
  ): Promise<void> {
    try {
      onStatus({ state: 'loading', progressText: 'Loading Model...', percent: 5 });
      let arrayBuffer: ArrayBuffer | null = null;

      if ('caches' in window) {
        try {
          const cache = await caches.open(CACHE_NAME);
          const cachedResponse = await cache.match(url);
          if (cachedResponse) {
            onStatus({
              state: 'loading',
              progressText: 'Loading Model from browser cache...',
              percent: 90,
            });
            arrayBuffer = await cachedResponse.arrayBuffer();
          }
        } catch {
          // Proceed with network fetch
        }
      }

      if (!arrayBuffer) {
        const response = await fetch(url, { mode: 'cors' });
        if (!response.ok) {
          throw new Error(`CORS / Load Error (HTTP ${response.status}) - Upload .onnx manually`);
        }

        const totalBytes = Number(response.headers.get('content-length') || 0);
        const reader = response.body?.getReader();

        if (reader) {
          const chunks: Uint8Array[] = [];
          let loadedBytes = 0;

          while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            if (value) {
              chunks.push(value);
              loadedBytes += value.byteLength;
              const percent =
                totalBytes > 0 ? Math.min(95, Math.round((loadedBytes / totalBytes) * 100)) : 50;
              const loadedMb = (loadedBytes / (1024 * 1024)).toFixed(1);
              const totalMb = totalBytes > 0 ? ` / ${(totalBytes / (1024 * 1024)).toFixed(1)} MB` : ' MB';
              onStatus({
                state: 'loading',
                progressText: `Loading Model... (${loadedMb}${totalMb})`,
                percent,
              });
            }
          }

          const merged = new Uint8Array(loadedBytes);
          let offset = 0;
          for (const chunk of chunks) {
            merged.set(chunk, offset);
            offset += chunk.byteLength;
          }
          arrayBuffer = merged.buffer;

          if ('caches' in window) {
            try {
              const cache = await caches.open(CACHE_NAME);
              await cache.put(
                url,
                new Response(merged, {
                  headers: { 'Content-Type': 'application/octet-stream' },
                })
              );
            } catch {
              // Ignore quota errors
            }
          }
        } else {
          arrayBuffer = await response.arrayBuffer();
        }
      }

      const nameFromUrl = url.split('/').pop()?.split('?')[0] || 'best_fixed.onnx';
      await this.initializeSessionFromBuffer(arrayBuffer, nameFromUrl, onStatus);
    } catch (err) {
      const rawMsg = err instanceof Error ? err.message : 'Network/CORS error';
      const message = rawMsg.includes('Upload .onnx')
        ? rawMsg
        : `CORS / Load Error - Upload .onnx manually (${rawMsg})`;
      onStatus({ state: 'error', message });
    }
  }

  public async loadModelFromFile(
    file: File,
    onStatus: (status: ModelStatus) => void
  ): Promise<void> {
    try {
      onStatus({ state: 'loading', progressText: `Loading ${file.name}...`, percent: 70 });
      const buffer = await file.arrayBuffer();
      await this.initializeSessionFromBuffer(buffer, file.name, onStatus);
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to load local .onnx file.';
      onStatus({ state: 'error', message: `Load Error - ${message}` });
    }
  }

  private async initializeSessionFromBuffer(
    buffer: ArrayBuffer,
    modelName: string,
    onStatus: (status: ModelStatus) => void
  ): Promise<void> {
    onStatus({ state: 'loading', progressText: 'Initializing ONNX Runtime...', percent: 96 });

    const meta = extractOnnxMetadata(buffer);
    this.classNames = meta.names;
    this.inputSize = meta.inputSize;
    this.modelName = modelName;

    const entries = Object.entries(this.classNames).map(([k, v]) => [Number(k), v] as const);
    const positiveIds = entries
      .filter(([, name]) => isPositiveAccidentClass(name))
      .map(([id]) => id);

    this.hasDirectAccidentClass = positiveIds.length > 0;
    if (this.hasDirectAccidentClass) {
      this.relevantClassIds = positiveIds;
    } else {
      const cocoTrafficIds = entries
        .filter(([id, name]) => !isNegativeClass(name) && (VEHICLE_CLASS_IDS.has(id) || id === 0))
        .map(([id]) => id);
      this.relevantClassIds =
        cocoTrafficIds.length > 0 ? cocoTrafficIds : entries.map(([id]) => id);
    }

    if (this.prepCanvas.width !== this.inputSize) {
      this.prepCanvas.width = this.inputSize;
      this.prepCanvas.height = this.inputSize;
      this.inputBuffer = new Float32Array(3 * this.inputSize * this.inputSize);
    }

    ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/';
    ort.env.wasm.simd = true;
    ort.env.wasm.numThreads =
      typeof self !== 'undefined' && self.crossOriginIsolated
        ? Math.min(navigator.hardwareConcurrency || 2, 4)
        : 1;

    if (this.session) {
      await this.session.release();
      this.session = null;
    }

    let createdSession: ort.InferenceSession | null = null;
    let usedProvider: 'webgpu' | 'wasm' = 'wasm';

    const hasWebGpu = typeof navigator !== 'undefined' && 'gpu' in navigator;
    if (hasWebGpu) {
      try {
        createdSession = await ort.InferenceSession.create(buffer, {
          executionProviders: ['webgpu'],
          graphOptimizationLevel: 'all',
        });
        usedProvider = 'webgpu';
      } catch {
        createdSession = null;
      }
    }

    if (!createdSession) {
      createdSession = await ort.InferenceSession.create(buffer, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
      usedProvider = 'wasm';
    }

    this.session = createdSession;
    this.activeExecutionProvider = usedProvider;

    const numClasses = Object.keys(this.classNames).length;
    this.outputShapeStr = `[1,${4 + numClasses},8400]`;
    try {
      const dummy = new ort.Tensor('float32', new Float32Array(3 * this.inputSize * this.inputSize), [
        1,
        3,
        this.inputSize,
        this.inputSize,
      ]);
      const inputName = this.session.inputNames[0] || 'images';
      const warmOut = await this.session.run({ [inputName]: dummy });
      const outName = this.session.outputNames[0] || 'output0';
      const outTensor = warmOut[outName];
      if (outTensor?.dims) {
        this.outputShapeStr = `[${outTensor.dims.join(',')}]`;
      }
      (dummy as { dispose?: () => void }).dispose?.();
      for (const t of Object.values(warmOut)) {
        (t as { dispose?: () => void }).dispose?.();
      }
    } catch {
      // Keep inferred shape string
    }

    this.resetTracker();

    onStatus({
      state: 'ready',
      modelName: this.modelName,
      inputShape: `[1,3,${this.inputSize},${this.inputSize}]`,
      outputShape: this.outputShapeStr,
      executionProvider: this.activeExecutionProvider,
      classesCount: numClasses,
      hasDirectAccidentClass: this.hasDirectAccidentClass,
    });
  }

  private captureMotionFrame(video: HTMLVideoElement, historyLimit: number): void {
    this.motionCtx.drawImage(video, 0, 0, MOTION_W, MOTION_H);
    const rgba = this.motionCtx.getImageData(0, 0, MOTION_W, MOTION_H).data;
    const luma = new Uint8Array(MOTION_W * MOTION_H);
    for (let i = 0, p = 0; i < luma.length; i++, p += 4) {
      luma[i] = (rgba[p] * 77 + rgba[p + 1] * 150 + rgba[p + 2] * 29) >> 8;
    }
    this.motionHistory.push(luma);
    const maxLen = Math.max(3, historyLimit);
    while (this.motionHistory.length > maxLen) {
      this.motionHistory.shift();
    }
  }

  /**
   * v7 2.5-Second Multi-Step Pre-Impact Motion Gate (_compute_roi_peak_motion):
   * Expands ROI by 25% and inspects both consecutive frames and ~0.1s intervals across 2.5s history
   * so night/smoky crashes that come to a full stop retain high pre-impact motion scores while parked cars stay < 1.2.
   */
  private computeRoiPeakMotion(
    bboxXyxy: [number, number, number, number],
    vidW: number,
    vidH: number,
    fps: number
  ): number {
    if (this.motionHistory.length < 2) {
      return 999;
    }

    const sx = MOTION_W / Math.max(1, vidW);
    const sy = MOTION_H / Math.max(1, vidH);
    const [x1, y1, x2, y2] = bboxXyxy;
    const bw = Math.max(1, x2 - x1);
    const bh = Math.max(1, y2 - y1);

    const padX = bw * 0.25;
    const padY = bh * 0.25;

    const rx1 = Math.max(0, Math.floor((x1 - padX) * sx));
    const ry1 = Math.max(0, Math.floor((y1 - padY) * sy));
    const rx2 = Math.min(MOTION_W, Math.ceil((x2 + padX) * sx));
    const ry2 = Math.min(MOTION_H, Math.ceil((y2 + padY) * sy));

    const rw = rx2 - rx1;
    const rh = ry2 - ry1;
    if (rw <= 0 || rh <= 0) return 0;

    const pixelCount = rw * rh;
    const step = Math.max(1, Math.round(fps / 10));
    let peakDiff = 0;

    const measurePairMeanDiff = (a: Uint8Array, b: Uint8Array): number => {
      let sum = 0;
      for (let y = ry1; y < ry2; y++) {
        const rowOffset = y * MOTION_W;
        for (let x = rx1; x < rx2; x++) {
          const idx = rowOffset + x;
          sum += Math.abs(b[idx] - a[idx]);
        }
      }
      return sum / pixelCount;
    };

    for (let f = 1; f < this.motionHistory.length; f++) {
      const curr = this.motionHistory[f];
      const prevDiff = measurePairMeanDiff(this.motionHistory[f - 1], curr);
      if (prevDiff > peakDiff) {
        peakDiff = prevDiff;
      }

      if (f >= step) {
        const stepDiff = measurePairMeanDiff(this.motionHistory[f - step], curr);
        if (stepDiff > peakDiff) {
          peakDiff = stepDiff;
        }
      }
    }

    return peakDiff;
  }

  public async runAccidentDetectorFrame(
    video: HTMLVideoElement,
    config: DetectorConfig
  ): Promise<FrameInferenceResult> {
    if (!this.session) {
      throw new Error('ONNX model is not ready.');
    }

    const startPerf = performance.now();
    const vidW = video.videoWidth || 640;
    const vidH = video.videoHeight || 360;
    const targetSize = this.inputSize;

    const historyMaxLen = Math.max(15, Math.round(config.motionHistorySeconds * config.targetFps));
    this.captureMotionFrame(video, historyMaxLen);

    this.prepCtx.drawImage(video, 0, 0, targetSize, targetSize);
    const imageData = this.prepCtx.getImageData(0, 0, targetSize, targetSize).data;

    const channelStride = targetSize * targetSize;
    const inv255 = 1 / 255;
    for (let i = 0, p = 0; i < channelStride; i++, p += 4) {
      this.inputBuffer[i] = imageData[p] * inv255;
      this.inputBuffer[channelStride + i] = imageData[p + 1] * inv255;
      this.inputBuffer[2 * channelStride + i] = imageData[p + 2] * inv255;
    }

    const inputName = this.session.inputNames[0] || 'images';
    const inputTensor = new ort.Tensor('float32', this.inputBuffer, [1, 3, targetSize, targetSize]);
    const outputs = await this.session.run({ [inputName]: inputTensor });
    const outputName = this.session.outputNames[0] || 'output0';
    const outputTensor = outputs[outputName];

    const { detections, highestRawConfidence } = this.decodeYolov8OutputTensor(
      outputTensor,
      vidW,
      vidH,
      config
    );
    (inputTensor as { dispose?: () => void }).dispose?.();
    for (const t of Object.values(outputs)) {
      (t as { dispose?: () => void }).dispose?.();
    }
    const nmsDetections = nonMaxSuppression(detections, config.iouThreshold);

    const timestampSec = video.currentTime;
    const currentFrame = this.frameIndex++;

    const { confirmedBoxes, status, accidentTrigger } = this.evaluateV7Tracks(
      nmsDetections,
      timestampSec,
      vidW,
      vidH,
      currentFrame,
      config
    );

    const inferenceMs = Math.round(performance.now() - startPerf);

    return {
      frameIndex: currentFrame,
      confirmedBoxes,
      status,
      accidentDetected: status === 'Accident',
      accidentTrigger,
      highestRawConfidence,
      peakMotionScore: this.peakMotionScore,
      rejectedStaticCandidates: this.rejectedStaticCandidates,
      inferenceMs,
      timestampSec,
    };
  }

  private decodeYolov8OutputTensor(
    tensor: ort.Tensor,
    vidW: number,
    vidH: number,
    config: DetectorConfig
  ): { detections: RawDetection[]; highestRawConfidence: number } {
    const data = tensor.data as Float32Array;
    const dims = tensor.dims;
    const detections: RawDetection[] = [];
    let highestRawConfidence = 0;

    if (dims.length !== 3) {
      return { detections, highestRawConfidence };
    }

    const scaleX = vidW / this.inputSize;
    const scaleY = vidH / this.inputSize;

    // v7: use confTrack (0.20) for direct accident classes; keep vehicle fallback crisp down to 0.25
    const minScore = this.hasDirectAccidentClass ? config.confTrack : Math.max(0.25, config.confTrack);

    const channels = dims[1];
    const numAnchors = dims[2];
    const numClasses = channels - 4;
    if (numClasses <= 0) {
      return { detections, highestRawConfidence };
    }

    const classIdsToCheck = this.relevantClassIds;
    const checkCount = classIdsToCheck.length;

    for (let i = 0; i < numAnchors; i++) {
      let bestClass = -1;
      let bestScore = 0;

      for (let k = 0; k < checkCount; k++) {
        const c = classIdsToCheck[k];
        if (c >= numClasses) continue;
        const score = data[(4 + c) * numAnchors + i];
        if (score > bestScore) {
          bestScore = score;
          bestClass = c;
        }
      }

      if (bestScore > highestRawConfidence) {
        highestRawConfidence = bestScore;
      }

      if (bestScore < minScore || bestClass < 0) continue;

      const label = this.classNames[bestClass] || `class_${bestClass}`;
      if (isNegativeClass(label)) continue;

      const cx = data[0 * numAnchors + i];
      const cy = data[1 * numAnchors + i];
      const w = data[2 * numAnchors + i];
      const h = data[3 * numAnchors + i];

      const x1 = Math.max(0, (cx - w / 2) * scaleX);
      const y1 = Math.max(0, (cy - h / 2) * scaleY);
      const x2 = Math.min(vidW, (cx + w / 2) * scaleX);
      const y2 = Math.min(vidH, (cy + h / 2) * scaleY);
      if (x2 - x1 < 4 || y2 - y1 < 4) continue;

      detections.push({ x1, y1, x2, y2, confidence: bestScore, classId: bestClass, label });
    }

    return { detections, highestRawConfidence };
  }

  /**
   * v7 Night/Smoke Recall Boost & 2.5s Pre-Impact Motion Gate:
   * 1) Pre-Impact Motion Gate across 2.5s rolling history (rejects parked vehicles without dropping post-crash stops)
   * 2) Calibrated Dual-Threshold Hysteresis (confTrigger 0.28 / confTrack 0.20 / consecutive 2)
   * 3) Extended Grace-Period Coasting (maxMissedFrames 10) & EMA Bounding Box Smoothing
   */
  private evaluateV7Tracks(
    detections: RawDetection[],
    timestampSec: number,
    vidW: number,
    vidH: number,
    currentFrame: number,
    config: DetectorConfig
  ): {
    confirmedBoxes: BoundingBox[];
    status: DetectionStatusLevel;
    accidentTrigger: AccidentTrigger | null;
  } {
    const rawAccidentCandidates: Array<{
      bboxXyxy: [number, number, number, number];
      className: string;
      confidence: number;
      classId: number;
      reason: string;
      involvedLabels: string[];
    }> = [];

    if (this.hasDirectAccidentClass) {
      for (const det of detections) {
        rawAccidentCandidates.push({
          bboxXyxy: [
            Math.round(det.x1 * 100) / 100,
            Math.round(det.y1 * 100) / 100,
            Math.round(det.x2 * 100) / 100,
            Math.round(det.y2 * 100) / 100,
          ],
          className: det.label,
          confidence: det.confidence,
          classId: det.classId,
          reason: `Accident (${det.label}) ${(det.confidence * 100).toFixed(1)}%`,
          involvedLabels: [formatClassLabel(det.label)],
        });
      }
    } else {
      const matchedTrackIds = new Set<number>();
      const assigned: Array<{ det: RawDetection; track: TrackedVehicle }> = [];
      const frameDiag = Math.hypot(vidW, vidH);

      for (const det of detections) {
        const cx = (det.x1 + det.x2) / 2;
        const cy = (det.y1 + det.y2) / 2;
        let bestTrack: TrackedVehicle | null = null;
        let bestScore = 0;

        for (const track of this.vehicleTracks) {
          if (matchedTrackIds.has(track.trackId)) continue;
          if (track.label !== det.label) continue;

          const iou = computeIoU(det, track);
          const distNorm = Math.hypot(cx - track.cx, cy - track.cy) / Math.max(1, frameDiag);
          const matchScore = iou * 0.7 + Math.max(0, 1 - distNorm * 8) * 0.3;

          if ((iou > 0.12 || distNorm < 0.08) && matchScore > bestScore) {
            bestScore = matchScore;
            bestTrack = track;
          }
        }

        if (bestTrack) {
          matchedTrackIds.add(bestTrack.trackId);
          const dt = Math.max(0.05, Math.abs(timestampSec - bestTrack.lastTimestampSec));
          const distMoved = Math.hypot(cx - bestTrack.cx, cy - bestTrack.cy);
          const instantSpeed = distMoved / dt;

          bestTrack.prevSpeedPxPerSec = bestTrack.speedPxPerSec;
          bestTrack.speedPxPerSec = bestTrack.speedPxPerSec * 0.35 + instantSpeed * 0.65;
          bestTrack.x1 = det.x1;
          bestTrack.y1 = det.y1;
          bestTrack.x2 = det.x2;
          bestTrack.y2 = det.y2;
          bestTrack.cx = cx;
          bestTrack.cy = cy;
          bestTrack.lastTimestampSec = timestampSec;
          bestTrack.missedFrames = 0;
          bestTrack.confidence = det.confidence;

          assigned.push({ det, track: bestTrack });
        } else {
          const newTrack: TrackedVehicle = {
            trackId: this.nextVehicleTrackId++,
            label: det.label,
            classId: det.classId,
            x1: det.x1,
            y1: det.y1,
            x2: det.x2,
            y2: det.y2,
            cx,
            cy,
            speedPxPerSec: 0,
            prevSpeedPxPerSec: 0,
            lastTimestampSec: timestampSec,
            missedFrames: 0,
            confidence: det.confidence,
          };
          this.vehicleTracks.push(newTrack);
          matchedTrackIds.add(newTrack.trackId);
          assigned.push({ det, track: newTrack });
        }
      }

      for (const track of this.vehicleTracks) {
        if (!matchedTrackIds.has(track.trackId)) {
          track.missedFrames += 1;
        }
      }
      this.vehicleTracks = this.vehicleTracks.filter((t) => t.missedFrames <= 6);

      for (let i = 0; i < assigned.length; i++) {
        for (let j = i + 1; j < assigned.length; j++) {
          const a = assigned[i];
          const b = assigned[j];
          const aIsVehicle = VEHICLE_LABELS.has(a.det.label.toLowerCase());
          const bIsVehicle = VEHICLE_LABELS.has(b.det.label.toLowerCase());
          if (!aIsVehicle && !bIsVehicle) continue;

          const pairIou = computeIoU(a.det, b.det);
          if (pairIou < 0.18) continue;

          const aDecel =
            a.track.prevSpeedPxPerSec > 24 &&
            a.track.speedPxPerSec < a.track.prevSpeedPxPerSec * 0.65;
          const bDecel =
            b.track.prevSpeedPxPerSec > 24 &&
            b.track.speedPxPerSec < b.track.prevSpeedPxPerSec * 0.65;
          const hasKineticMotion =
            a.track.speedPxPerSec > 15 ||
            b.track.speedPxPerSec > 15 ||
            a.track.prevSpeedPxPerSec > 15 ||
            b.track.prevSpeedPxPerSec > 15;

          if (!hasKineticMotion && !aDecel && !bDecel && pairIou < 0.30) continue;

          const impactConfidence = Math.min(
            0.98,
            ((a.det.confidence + b.det.confidence) / 2) * 0.58 +
              Math.min(0.32, pairIou * 0.85) +
              (aDecel || bDecel ? 0.12 : 0)
          );

          if (impactConfidence >= config.confTrack) {
            const ux1 = Math.round(Math.min(a.det.x1, b.det.x1) * 100) / 100;
            const uy1 = Math.round(Math.min(a.det.y1, b.det.y1) * 100) / 100;
            const ux2 = Math.round(Math.max(a.det.x2, b.det.x2) * 100) / 100;
            const uy2 = Math.round(Math.max(a.det.y2, b.det.y2) * 100) / 100;
            const labelA = `${formatClassLabel(a.det.label)} #${a.track.trackId}`;
            const labelB = `${formatClassLabel(b.det.label)} #${b.track.trackId}`;
            const severityClass = pairIou >= 0.30 ? 'severe' : 'accident';

            rawAccidentCandidates.push({
              bboxXyxy: [ux1, uy1, ux2, uy2],
              className: severityClass,
              confidence: impactConfidence,
              classId: a.det.classId,
              reason: `Accident (${severityClass}) ${(impactConfidence * 100).toFixed(1)}%`,
              involvedLabels: [labelA, labelB],
            });
          }
        }
      }
    }

    const sortedDets = [...rawAccidentCandidates].sort((a, b) => b.confidence - a.confidence);
    const updatedTracks: AccidentTrack[] = [];
    const confirmedTracks: AccidentTrack[] = [];
    const usedIndices = new Set<number>();
    const maxStaticFrames = Math.round(config.maxStaticTrackSeconds * config.targetFps);
    const warmupFrames = Math.max(4, Math.round(0.6 * config.targetFps));

    for (const det of sortedDets) {
      let bestIou = 0;
      let bestIdx = -1;

      for (let idx = 0; idx < this.activeAccidentTracks.length; idx++) {
        if (usedIndices.has(idx)) continue;
        const iouVal = computeIoUArr(det.bboxXyxy, this.activeAccidentTracks[idx].bboxXyxy);
        if (iouVal >= config.persistenceIoUMin && iouVal > bestIou) {
          bestIou = iouVal;
          bestIdx = idx;
        }
      }

      if (bestIdx !== -1) {
        usedIndices.add(bestIdx);
        const prevTrk = this.activeAccidentTracks[bestIdx];
        const smoothedBox = smoothBbox(prevTrk.bboxXyxy, det.bboxXyxy, config.bboxSmoothingAlpha);
        const wasConfirmed = prevTrk.confirmed;

        const hits =
          det.confidence >= config.confTrigger || wasConfirmed ? prevTrk.hits + 1 : prevTrk.hits;

        let motionValidated = prevTrk.motionValidated;
        if (!motionValidated) {
          const peakMotion = this.computeRoiPeakMotion(smoothedBox, vidW, vidH, config.targetFps);
          if (peakMotion > this.peakMotionScore && peakMotion < 900) {
            this.peakMotionScore = Math.round(peakMotion * 100) / 100;
          }
          const isWarmupBypass =
            currentFrame < warmupFrames &&
            det.confidence >= config.highConfStaticBypass;
          motionValidated =
            !config.enableMotionGate ||
            peakMotion >= config.minImpactMotionScore ||
            isWarmupBypass;
          if (!motionValidated) {
            this.rejectedStaticCandidates += 1;
          }
        }

        const boxShift = Math.max(
          Math.abs(prevTrk.bboxXyxy[0] - det.bboxXyxy[0]),
          Math.abs(prevTrk.bboxXyxy[1] - det.bboxXyxy[1]),
          Math.abs(prevTrk.bboxXyxy[2] - det.bboxXyxy[2]),
          Math.abs(prevTrk.bboxXyxy[3] - det.bboxXyxy[3])
        );
        const staticFrames = boxShift < 1.5 ? prevTrk.staticFrames + 1 : 0;
        if (staticFrames > maxStaticFrames) {
          continue;
        }

        const isConfirmed =
          (wasConfirmed || hits >= config.consecutiveFramesRequired) && motionValidated;

        const trackEntry: AccidentTrack = {
          trackId: prevTrk.trackId,
          bboxXyxy: smoothedBox,
          className: det.confidence >= config.confTrigger ? det.className : prevTrk.className,
          confidence: Math.round(Math.max(det.confidence, prevTrk.confidence * 0.95) * 10000) / 10000,
          classId: det.classId,
          hits,
          missedFrames: 0,
          staticFrames,
          motionValidated,
          confirmed: isConfirmed,
          reason: det.reason,
          involvedLabels: det.involvedLabels,
        };
        updatedTracks.push(trackEntry);
        if (isConfirmed) {
          confirmedTracks.push(trackEntry);
        }
      } else {
        if (det.confidence < config.confTrigger) {
          continue;
        }

        const peakMotion = this.computeRoiPeakMotion(det.bboxXyxy, vidW, vidH, config.targetFps);
        if (peakMotion > this.peakMotionScore && peakMotion < 900) {
          this.peakMotionScore = Math.round(peakMotion * 100) / 100;
        }
        const isWarmupBypass =
          currentFrame < warmupFrames &&
          det.confidence >= config.highConfStaticBypass;
        const motionValidated =
          !config.enableMotionGate ||
          peakMotion >= config.minImpactMotionScore ||
          isWarmupBypass;

        if (!motionValidated) {
          this.rejectedStaticCandidates += 1;
          continue;
        }

        const isConfirmed = 1 >= config.consecutiveFramesRequired && motionValidated;
        const trackEntry: AccidentTrack = {
          trackId: this.nextAccidentTrackId++,
          bboxXyxy: det.bboxXyxy,
          className: det.className,
          confidence: det.confidence,
          classId: det.classId,
          hits: 1,
          missedFrames: 0,
          staticFrames: 0,
          motionValidated,
          confirmed: isConfirmed,
          reason: det.reason,
          involvedLabels: det.involvedLabels,
        };
        updatedTracks.push(trackEntry);
        if (isConfirmed) {
          confirmedTracks.push(trackEntry);
        }
      }
    }

    for (let idx = 0; idx < this.activeAccidentTracks.length; idx++) {
      if (usedIndices.has(idx)) continue;
      const trk = this.activeAccidentTracks[idx];
      const missed = trk.missedFrames + 1;
      if (trk.confirmed && missed <= config.maxMissedFrames) {
        const coasted: AccidentTrack = {
          ...trk,
          missedFrames: missed,
        };
        updatedTracks.push(coasted);
        confirmedTracks.push(coasted);
      }
    }

    this.activeAccidentTracks = updatedTracks;

    if (confirmedTracks.length === 0) {
      return {
        confirmedBoxes: [],
        status: 'Normal',
        accidentTrigger: null,
      };
    }

    const bestDet = confirmedTracks.reduce((best, cur) =>
      cur.confidence > best.confidence ? cur : best
    );

    const confirmedBoxes: BoundingBox[] = confirmedTracks.map((cand) => ({
      id: `acc-${cand.trackId}`,
      trackId: cand.trackId,
      x1: cand.bboxXyxy[0],
      y1: cand.bboxXyxy[1],
      x2: cand.bboxXyxy[2],
      y2: cand.bboxXyxy[3],
      confidence: cand.confidence,
      classId: cand.classId,
      label: cand.className,
      isAccidentInvolved: true,
      isDirectAccidentClass: true,
    }));

    const trigger: AccidentTrigger = {
      className: bestDet.className,
      confidence: bestDet.confidence,
      reason: bestDet.reason,
      bboxXyxy: bestDet.bboxXyxy,
      collisionBox: {
        x1: bestDet.bboxXyxy[0],
        y1: bestDet.bboxXyxy[1],
        x2: bestDet.bboxXyxy[2],
        y2: bestDet.bboxXyxy[3],
      },
      involvedLabels: bestDet.involvedLabels,
    };

    return {
      confirmedBoxes,
      status: 'Accident',
      accidentTrigger: trigger,
    };
  }
}

export function drawDetectionsOnCanvas(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  confirmedBoxes: BoundingBox[],
  status: DetectionStatusLevel,
  cameraLocation = 'CCTV-01 - Jl. Sudirman KM 4.2',
  frameIndex = 0
): void {
  ctx.clearRect(0, 0, width, height);

  const isAccident = status === 'Accident' && confirmedBoxes.length > 0;
  const bannerHeight = Math.max(30, Math.round(height * 0.065));
  const bannerColor = isAccident ? 'rgba(220, 38, 38, 0.92)' : 'rgba(22, 163, 74, 0.85)';
  const statusText = isAccident ? 'STATUS: ACCIDENT' : 'STATUS: NORMAL';

  ctx.save();
  ctx.fillStyle = bannerColor;
  ctx.fillRect(0, 0, width, bannerHeight);

  const fontSize = Math.max(11, Math.min(16, Math.round(bannerHeight * 0.44)));
  ctx.font = `600 ${fontSize}px "IBM Plex Mono", monospace`;
  ctx.fillStyle = '#FFFFFF';
  ctx.fillText(statusText, 12, Math.round(bannerHeight * 0.66));

  const metaText = `${cameraLocation} | Frame #${frameIndex}`;
  ctx.font = `500 ${Math.max(10, fontSize - 2)}px "IBM Plex Mono", monospace`;
  const metaW = ctx.measureText(metaText).width;
  if (width > metaW + 260) {
    ctx.fillStyle = 'rgba(248, 250, 252, 0.92)';
    ctx.fillText(metaText, width - metaW - 12, Math.round(bannerHeight * 0.65));
  }
  ctx.restore();

  if (!isAccident) return;

  for (const box of confirmedBoxes) {
    const bw = box.x2 - box.x1;
    const bh = box.y2 - box.y1;
    const strokeColor = getSeverityColorHex(box.label);

    ctx.save();
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = 3;
    ctx.strokeRect(box.x1, box.y1, bw, bh);

    const labelText = `Accident (${box.label}) ${(box.confidence * 100).toFixed(1)}%`;
    ctx.font = '600 12px "IBM Plex Mono", monospace';
    const metrics = ctx.measureText(labelText);
    const labelW = metrics.width + 10;
    const labelH = 20;
    const labelY = Math.max(bannerHeight + 2, box.y1 >= labelH + 2 ? box.y1 - labelH : box.y1);

    ctx.fillStyle = strokeColor;
    ctx.fillRect(box.x1, labelY, labelW, labelH);

    ctx.fillStyle = '#FFFFFF';
    ctx.fillText(labelText, box.x1 + 5, labelY + 14);
    ctx.restore();
  }
}

export function formatVideoTimestamp(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '00:00';
  const hrs = Math.floor(seconds / 3600);
  const mins = Math.floor((seconds % 3600) / 60);
  const secs = Math.floor(seconds % 60);
  if (hrs > 0) {
    return `${String(hrs).padStart(2, '0')}:${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
  }
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}
