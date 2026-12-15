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

export const HF_PROXY_MODEL_URL = '/api/model/huggingface';

const CACHE_NAME = 'roadwatch-onnx-models-v1';
const GRAY_W = 320;
const GRAY_H = 180;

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

const NEGATIVE_TOKENS = [
  'non', 
  'no_', 
  'no-', 
  'normal', 
  'safe', 
  'negative', 
  'background'
];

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

const SRGB_TO_LIN_LUT = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  const c = i / 255;
  SRGB_TO_LIN_LUT[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

const Y_TO_LAB_L_LUT = new Uint8Array(4096);
for (let i = 0; i < 4096; i++) {
  const y = i / 4095;
  const lStar = y > 0.008856 ? 116 * Math.cbrt(y) - 16 : 903.3 * y;
  Y_TO_LAB_L_LUT[i] = Math.max(0, Math.min(255, Math.round(lStar * 2.55)));
}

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

function percentile(values: number[], p: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const rank = (p / 100) * (sorted.length - 1);
  const lo = Math.floor(rank);
  const hi = Math.ceil(rank);
  const frac = rank - lo;
  return sorted[lo] * (1 - frac) + sorted[hi] * frac;
}

function median(values: number[]): number {
  return percentile(values, 50);
}

function mean(values: number[]): number {
  if (values.length === 0) return 0;
  let s = 0;
  for (const v of values) s += v;
  return s / values.length;
}

/**
 * Separable 5x5 Gaussian blur [1, 4, 6, 4, 1] / 16 to suppress sensor/compression flicker before ROI motion checks.
 */
function gaussianBlur5x5(src: Uint8Array, w: number, h: number): Uint8Array {
  const temp = new Float32Array(w * h);
  const dst = new Uint8Array(w * h);

  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const xm2 = x >= 2 ? x - 2 : 0;
      const xm1 = x >= 1 ? x - 1 : 0;
      const xp1 = x + 1 < w ? x + 1 : w - 1;
      const xp2 = x + 2 < w ? x + 2 : w - 1;
      temp[row + x] =
        (src[row + xm2] +
          4 * src[row + xm1] +
          6 * src[row + x] +
          4 * src[row + xp1] +
          src[row + xp2]) *
        0.0625;
    }
  }

  for (let y = 0; y < h; y++) {
    const ym2 = (y >= 2 ? y - 2 : 0) * w;
    const ym1 = (y >= 1 ? y - 1 : 0) * w;
    const y0 = y * w;
    const yp1 = (y + 1 < h ? y + 1 : h - 1) * w;
    const yp2 = (y + 2 < h ? y + 2 : h - 1) * w;
    for (let x = 0; x < w; x++) {
      const v =
        (temp[ym2 + x] +
          4 * temp[ym1 + x] +
          6 * temp[y0 + x] +
          4 * temp[yp1 + x] +
          temp[yp2 + x]) *
        0.0625;
      dst[y0 + x] = Math.max(0, Math.min(255, Math.round(v)));
    }
  }

  return dst;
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

interface TrajectoryPoint {
  t: number;
  cx: number;
  cy: number;
  bw: number;
  bh: number;
}

interface GrayHistoryEntry {
  t: number;
  gray: Uint8Array;
}

interface LimbadV8_2Track {
  id: number;
  bbox: [number, number, number, number];
  clsName: string;
  classId: number;
  conf: number;
  peakConf: number;
  streak: number;
  missed: number;
  lastSeenSec: number;
  isConfirmed: boolean;
  statusTag: string;
  crashReason: string;
  peakSpeed: number;
  netDisp: number;
  trajHistory: TrajectoryPoint[];
  involvedLabels: string[];
}

interface ConfirmedAccidentZone {
  trackId: number;
  bbox: [number, number, number, number];
  crashReason: string;
  lastSeenSec: number;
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
  const areaA = Math.max(1e-6, (a.x2 - a.x1) * (a.y2 - a.y1));
  const areaB = Math.max(1e-6, (b.x2 - b.x1) * (b.y2 - b.y1));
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

function boxCenterDistNorm(
  a: [number, number, number, number],
  b: [number, number, number, number],
  diagLen: number
): number {
  const ax = 0.5 * (a[0] + a[2]);
  const ay = 0.5 * (a[1] + a[3]);
  const bx = 0.5 * (b[0] + b[2]);
  const by = 0.5 * (b[1] + b[3]);
  return Math.hypot(ax - bx, ay - by) / Math.max(1, diagLen);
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

/**
 * OpenCV-equivalent 8x8 tile CLAHE on CIE L* channel (0..255).
 */
function applyTileClahe(
  lPlane: Uint8Array,
  width: number,
  height: number,
  clipLimit: number,
  gridX: number,
  gridY: number
): Uint8Array {
  const gx = Math.max(2, gridX);
  const gy = Math.max(2, gridY);
  const tileW = width / gx;
  const tileH = height / gy;

  const luts = new Uint8Array(gx * gy * 256);

  for (let ty = 0; ty < gy; ty++) {
    const yStart = Math.floor(ty * tileH);
    const yEnd = ty === gy - 1 ? height : Math.floor((ty + 1) * tileH);

    for (let tx = 0; tx < gx; tx++) {
      const xStart = Math.floor(tx * tileW);
      const xEnd = tx === gx - 1 ? width : Math.floor((tx + 1) * tileW);

      const hist = new Int32Array(256);
      let count = 0;
      for (let y = yStart; y < yEnd; y++) {
        const rowOff = y * width;
        for (let x = xStart; x < xEnd; x++) {
          hist[lPlane[rowOff + x]]++;
          count++;
        }
      }

      if (count === 0) continue;

      const clipVal = Math.max(1, Math.round((clipLimit * count) / 256));
      let excess = 0;
      for (let b = 0; b < 256; b++) {
        if (hist[b] > clipVal) {
          excess += hist[b] - clipVal;
          hist[b] = clipVal;
        }
      }

      const avgInc = Math.floor(excess / 256);
      const rem = excess % 256;
      for (let b = 0; b < 256; b++) {
        hist[b] += avgInc + (b < rem ? 1 : 0);
      }

      const lutOffset = (ty * gx + tx) * 256;
      let cdf = 0;
      const scale = 255 / count;
      for (let b = 0; b < 256; b++) {
        cdf += hist[b];
        luts[lutOffset + b] = Math.min(255, Math.round(cdf * scale));
      }
    }
  }

  const out = new Uint8Array(width * height);
  for (let y = 0; y < height; y++) {
    const fy = (y + 0.5) / tileH - 0.5;
    const ty0 = Math.max(0, Math.min(gy - 1, Math.floor(fy)));
    const ty1 = Math.min(gy - 1, ty0 + 1);
    const wy = fy <= 0 ? 0 : fy >= gy - 1 ? 0 : fy - ty0;
    const rowOff = y * width;

    for (let x = 0; x < width; x++) {
      const fx = (x + 0.5) / tileW - 0.5;
      const tx0 = Math.max(0, Math.min(gx - 1, Math.floor(fx)));
      const tx1 = Math.min(gx - 1, tx0 + 1);
      const wx = fx <= 0 ? 0 : fx >= gx - 1 ? 0 : fx - tx0;

      const val = lPlane[rowOff + x];
      const v00 = luts[(ty0 * gx + tx0) * 256 + val];
      const v10 = luts[(ty0 * gx + tx1) * 256 + val];
      const v01 = luts[(ty1 * gx + tx0) * 256 + val];
      const v11 = luts[(ty1 * gx + tx1) * 256 + val];

      const top = v00 + (v10 - v00) * wx;
      const bot = v01 + (v11 - v01) * wx;
      out[rowOff + x] = Math.min(255, Math.max(0, Math.round(top + (bot - top) * wy)));
    }
  }

  return out;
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

  private grayHistory: GrayHistoryEntry[] = [];
  private vehicleTracks: TrackedVehicle[] = [];
  private activeTracks: LimbadV8_2Track[] = [];
  private confirmedAccidentZones: ConfirmedAccidentZone[] = [];
  private nextVehicleTrackId = 1;
  private nextTrackId = 1;
  private frameIndex = 0;
  private rejectedStationaryCandidates = 0;
  private rejectedTurningOrCruiseCandidates = 0;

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
  }

  public resetTracker(): void {
    this.vehicleTracks = [];
    this.activeTracks = [];
    this.confirmedAccidentZones = [];
    this.grayHistory = [];
    this.nextVehicleTrackId = 1;
    this.nextTrackId = 1;
    this.frameIndex = 0;
    this.rejectedStationaryCandidates = 0;
    this.rejectedTurningOrCruiseCandidates = 0;
  }

  public clearConfirmedLocks(): void {
    this.activeTracks = this.activeTracks.filter((t) => !t.isConfirmed);
    this.confirmedAccidentZones = [];
  }

  public isReady(): boolean {
    return this.session !== null;
  }

  private async streamResponseWithProgress(
    response: Response,
    label: string,
    onStatus: (status: ModelStatus) => void
  ): Promise<Uint8Array> {
    const totalBytes = Number(response.headers.get('content-length') || 0);
    const reader = response.body?.getReader();

    if (!reader) {
      const buf = await response.arrayBuffer();
      return new Uint8Array(buf);
    }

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
        const totalMb =
          totalBytes > 0 ? ` / ${(totalBytes / (1024 * 1024)).toFixed(1)} MB` : ' MB';
        onStatus({
          state: 'loading',
          progressText: `${label} (${loadedMb}${totalMb})`,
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
    return merged;
  }

  public async loadModelFromUrl(
    url: string,
    onStatus: (status: ModelStatus) => void
  ): Promise<void> {
    try {
      onStatus({
        state: 'loading',
        progressText: 'Importing model from Hugging Face...',
        percent: 5,
      });
      let arrayBuffer: ArrayBuffer | null = null;

      if ('caches' in window) {
        try {
          const cache = await caches.open(CACHE_NAME);
          const cachedResponse = await cache.match(url);
          if (cachedResponse) {
            onStatus({
              state: 'loading',
              progressText: 'Loading Hugging Face model from browser cache...',
              percent: 90,
            });
            arrayBuffer = await cachedResponse.arrayBuffer();
          }
        } catch {
          // Proceed with network fetch
        }
      }

      if (!arrayBuffer) {
        let mergedBytes: Uint8Array | null = null;

        try {
          const directResp = await fetch(url, { mode: 'cors' });
          if (directResp.ok) {
            mergedBytes = await this.streamResponseWithProgress(
              directResp,
              'Importing Hugging Face model...',
              onStatus
            );
          }
        } catch {
          mergedBytes = null;
        }

        if (!mergedBytes) {
          onStatus({
            state: 'loading',
            progressText: 'Importing Hugging Face model via server relay...',
            percent: 12,
          });
          const relayResp = await fetch(HF_PROXY_MODEL_URL);
          if (!relayResp.ok) {
            throw new Error(`Hugging Face model error (HTTP ${relayResp.status})`);
          }
          mergedBytes = await this.streamResponseWithProgress(
            relayResp,
            'Importing Hugging Face model...',
            onStatus
          );
        }

        arrayBuffer = mergedBytes.buffer.slice(
          mergedBytes.byteOffset,
          mergedBytes.byteOffset + mergedBytes.byteLength
        ) as ArrayBuffer;

        if ('caches' in window) {
          try {
            const cache = await caches.open(CACHE_NAME);
            await cache.put(
              url,
              new Response(arrayBuffer, {
                headers: { 'Content-Type': 'application/octet-stream' },
              })
            );
          } catch {
            // Ignore quota errors
          }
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

  /**
   * LIMBAD v8.1 Adaptive Night Vision + Letterbox + 5x5 Blurred Gray History
   */
  private preprocessLightingAndLetterbox(
    video: HTMLVideoElement,
    vidW: number,
    vidH: number,
    config: DetectorConfig
  ): {
    ratio: number;
    dw: number;
    dh: number;
    isNight: boolean;
    meanLuma: number;
  } {
    const targetSize = this.inputSize;
    const ratio = Math.min(targetSize / Math.max(1, vidH), targetSize / Math.max(1, vidW));
    const newW = Math.max(1, Math.round(vidW * ratio));
    const newH = Math.max(1, Math.round(vidH * ratio));
    const dw = (targetSize - newW) / 2;
    const dh = (targetSize - newH) / 2;
    const padLeft = Math.max(0, Math.round(dw - 0.1));
    const padTop = Math.max(0, Math.round(dh - 0.1));

    this.prepCtx.fillStyle = 'rgb(114, 114, 114)';
    this.prepCtx.fillRect(0, 0, targetSize, targetSize);
    this.prepCtx.drawImage(video, padLeft, padTop, newW, newH);

    const imageData = this.prepCtx.getImageData(0, 0, targetSize, targetSize).data;

    const activeL = new Uint8Array(newW * newH);
    const lumaHist = new Uint32Array(256);
    let sumL = 0;

    for (let y = 0; y < newH; y++) {
      const canvasRow = (padTop + y) * targetSize;
      const activeRow = y * newW;
      for (let x = 0; x < newW; x++) {
        const p = (canvasRow + padLeft + x) * 4;
        const rLin = SRGB_TO_LIN_LUT[imageData[p]];
        const gLin = SRGB_TO_LIN_LUT[imageData[p + 1]];
        const bLin = SRGB_TO_LIN_LUT[imageData[p + 2]];
        const yLin = 0.2126729 * rLin + 0.7151522 * gLin + 0.072175 * bLin;
        const yIdx = Math.min(4095, Math.max(0, Math.round(yLin * 4095)));
        const lVal = Y_TO_LAB_L_LUT[yIdx];
        activeL[activeRow + x] = lVal;
        lumaHist[lVal]++;
        sumL += lVal;
      }
    }

    const meanLuma = sumL / Math.max(1, activeL.length);
    const halfPixels = activeL.length * 0.5;
    let cumPixels = 0;
    let medianLuma = 0;
    for (let b = 0; b < 256; b++) {
      cumPixels += lumaHist[b];
      if (cumPixels >= halfPixels) {
        medianLuma = b;
        break;
      }
    }
    const isNight =
      config.enableNightClahe &&
      (meanLuma < config.nightLumaThreshold || medianLuma < 88);

    if (isNight) {
      const enhancedL = applyTileClahe(
        activeL,
        newW,
        newH,
        config.claheClipLimit,
        config.claheGridSize[0],
        config.claheGridSize[1]
      );

      for (let y = 0; y < newH; y++) {
        const canvasRow = (padTop + y) * targetSize;
        const activeRow = y * newW;
        for (let x = 0; x < newW; x++) {
          const idx = activeRow + x;
          const oldL = activeL[idx];
          const newL = enhancedL[idx];
          const p = (canvasRow + padLeft + x) * 4;
          if (newL > oldL) {
            const highlightGuard =
              oldL >= 170 ? Math.max(1.0, 1.0 + (220 - oldL) / 100) : 4.2;
            const scale = Math.min(highlightGuard, newL / Math.max(6, oldL));
            const darkBoost = oldL < 24 ? Math.round((newL - oldL) * 0.28) : 0;
            imageData[p] = Math.min(255, Math.round(imageData[p] * scale) + darkBoost);
            imageData[p + 1] = Math.min(255, Math.round(imageData[p + 1] * scale) + darkBoost);
            imageData[p + 2] = Math.min(255, Math.round(imageData[p + 2] * scale) + darkBoost);
          } else if (oldL > 190 && newL < oldL) {
            const glareAtten = Math.max(0.84, newL / oldL);
            imageData[p] = Math.round(imageData[p] * glareAtten);
            imageData[p + 1] = Math.round(imageData[p + 1] * glareAtten);
            imageData[p + 2] = Math.round(imageData[p + 2] * glareAtten);
          }
        }
      }
    }

    const channelStride = targetSize * targetSize;
    const inv255 = 1 / 255;
    for (let i = 0, p = 0; i < channelStride; i++, p += 4) {
      this.inputBuffer[i] = imageData[p] * inv255;
      this.inputBuffer[channelStride + i] = imageData[p + 1] * inv255;
      this.inputBuffer[2 * channelStride + i] = imageData[p + 2] * inv255;
    }

    // Build GRAY_W x GRAY_H blurred grayscale frame and append to rolling grayHistory
    const rawGray = new Uint8Array(GRAY_W * GRAY_H);
    for (let gy = 0; gy < GRAY_H; gy++) {
      const srcY = Math.min(newH - 1, Math.floor(((gy + 0.5) * newH) / GRAY_H));
      const canvasRow = (padTop + srcY) * targetSize;
      const grayRow = gy * GRAY_W;
      for (let gx = 0; gx < GRAY_W; gx++) {
        const srcX = Math.min(newW - 1, Math.floor(((gx + 0.5) * newW) / GRAY_W));
        const p = (canvasRow + padLeft + srcX) * 4;
        rawGray[grayRow + gx] =
          (imageData[p] * 77 + imageData[p + 1] * 150 + imageData[p + 2] * 29) >> 8;
      }
    }

    const blurredGray = gaussianBlur5x5(rawGray, GRAY_W, GRAY_H);
    const timestampSec = video.currentTime;
    this.grayHistory.push({ t: timestampSec, gray: blurredGray });
    while (
      this.grayHistory.length > 2 &&
      timestampSec - this.grayHistory[0].t > config.motionHistorySeconds
    ) {
      this.grayHistory.shift();
    }

    return { ratio, dw, dh, isNight, meanLuma };
  }

  /**
   * LIMBAD v8.2 Core-Crop ROI Peak Motion (_compute_roi_peak_motion):
   * Inspects inner 60% ROI across curr vs t-1 and closest snapshot >= 0.08s earlier in grayHistory.
   */
  private computeRoiPeakMotion(
    bbox: [number, number, number, number],
    vidW: number,
    vidH: number
  ): number {
    if (this.grayHistory.length < 2) {
      return 0;
    }

    const sx = GRAY_W / Math.max(1, vidW);
    const sy = GRAY_H / Math.max(1, vidH);
    const [x1, y1, x2, y2] = bbox;
    const bw = x2 - x1;
    const bh = y2 - y1;

    let ix1 = Math.max(0, Math.floor((x1 + 0.2 * bw) * sx));
    let iy1 = Math.max(0, Math.floor((y1 + 0.2 * bh) * sy));
    let ix2 = Math.min(GRAY_W, Math.floor((x2 - 0.2 * bw) * sx));
    let iy2 = Math.min(GRAY_H, Math.floor((y2 - 0.2 * bh) * sy));

    if (ix2 - ix1 < 3 || iy2 - iy1 < 3) {
      ix1 = Math.max(0, Math.floor(x1 * sx));
      iy1 = Math.max(0, Math.floor(y1 * sy));
      ix2 = Math.min(GRAY_W, Math.ceil(x2 * sx));
      iy2 = Math.min(GRAY_H, Math.ceil(y2 * sy));
      if (ix2 - ix1 < 2 || iy2 - iy1 < 2) {
        return 0;
      }
    }

    const currEntry = this.grayHistory[this.grayHistory.length - 1];
    const curr = currEntry.gray;
    const compareIndices = [this.grayHistory.length - 2];

    for (let idx = this.grayHistory.length - 2; idx >= 0; idx--) {
      if (currEntry.t - this.grayHistory[idx].t >= 0.08) {
        if (idx !== this.grayHistory.length - 2) {
          compareIndices.push(idx);
        }
        break;
      }
    }

    const pixelCount = (ix2 - ix1) * (iy2 - iy1);
    let maxScore = 0;

    for (const cmpIdx of compareIndices) {
      const prev = this.grayHistory[cmpIdx].gray;
      let sum = 0;
      for (let y = iy1; y < iy2; y++) {
        const rowOff = y * GRAY_W;
        for (let x = ix1; x < ix2; x++) {
          const idx = rowOff + x;
          sum += Math.abs(curr[idx] - prev[idx]);
        }
      }
      const score = sum / Math.max(1, pixelCount);
      if (score > maxScore) {
        maxScore = score;
      }
    }

    return maxScore;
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

    const { ratio, dw, dh, isNight, meanLuma } = this.preprocessLightingAndLetterbox(
      video,
      vidW,
      vidH,
      config
    );

    const inputName = this.session.inputNames[0] || 'images';
    const inputTensor = new ort.Tensor('float32', this.inputBuffer, [1, 3, targetSize, targetSize]);
    const outputs = await this.session.run({ [inputName]: inputTensor });
    const outputName = this.session.outputNames[0] || 'output0';
    const outputTensor = outputs[outputName];

    const { detections, highestRawConfidence } = this.decodeYolov8OutputTensor(
      outputTensor,
      vidW,
      vidH,
      ratio,
      dw,
      dh,
      config
    );
    (inputTensor as { dispose?: () => void }).dispose?.();
    for (const t of Object.values(outputs)) {
      (t as { dispose?: () => void }).dispose?.();
    }

    const nmsDetections = nonMaxSuppression(detections, config.iouThreshold);
    const timestampSec = video.currentTime;
    const currentFrame = this.frameIndex++;

    const { confirmedBoxes, status, accidentTrigger } = this.evaluateV8_1Tracks(
      nmsDetections,
      timestampSec,
      vidW,
      vidH,
      isNight,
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
      isNight,
      meanLuma: Math.round(meanLuma * 10) / 10,
      rejectedStationaryCandidates: this.rejectedStationaryCandidates,
      rejectedTurningOrCruiseCandidates: this.rejectedTurningOrCruiseCandidates,
      inferenceMs,
      timestampSec,
    };
  }

  private decodeYolov8OutputTensor(
    tensor: ort.Tensor,
    vidW: number,
    vidH: number,
    ratio: number,
    dw: number,
    dh: number,
    config: DetectorConfig
  ): { detections: RawDetection[]; highestRawConfidence: number } {
    const data = tensor.data as Float32Array;
    const dims = tensor.dims;
    const detections: RawDetection[] = [];
    let highestRawConfidence = 0;

    if (dims.length !== 3) {
      return { detections, highestRawConfidence };
    }

    const minScore = this.hasDirectAccidentClass
      ? config.confTrack
      : Math.max(0.16, config.confTrack);

    const channels = dims[1];
    const numAnchors = dims[2];
    const numClasses = channels - 4;
    if (numClasses <= 0) {
      return { detections, highestRawConfidence };
    }

    const classIdsToCheck = this.relevantClassIds;
    const checkCount = classIdsToCheck.length;
    const invRatio = 1 / Math.max(1e-6, ratio);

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

      const x1 = Math.max(0, (cx - w / 2 - dw) * invRatio);
      const y1 = Math.max(0, (cy - h / 2 - dh) * invRatio);
      const x2 = Math.min(vidW, (cx + w / 2 - dw) * invRatio);
      const y2 = Math.min(vidH, (cy + h / 2 - dh) * invRatio);
      if (x2 - x1 <= 8 || y2 - y1 <= 8) continue;

      detections.push({ x1, y1, x2, y2, confidence: bestScore, classId: bestClass, label });
    }

    return { detections, highestRawConfidence };
  }

  /**
   * LIMBAD v8.2 2-Stage + Post-Crash Scene Lock (_evaluate_track_physics):
   * - Confirmed tracks stay locked regardless of temporary smoke/glare confidence dips.
   * - Unconfirmed tracks must pass Stage 1 (Anti-Stationary) & Stage 2 (Crash Kinematics).
   */
  private evaluateTrackPhysics(
    track: LimbadV8_2Track,
    allTracks: LimbadV8_2Track[],
    diagLen: number,
    roiMotion: number,
    isNight: boolean,
    config: DetectorConfig
  ): { passed: boolean; reason: string } {
    if (track.isConfirmed) {
      return { passed: true, reason: track.crashReason || 'CONFIRMED_LOCKED' };
    }

    const reqConf = isNight ? config.confTriggerNight : config.confTriggerDay;
    const hasNightConf = isNight && track.peakConf >= reqConf && track.conf >= config.confTrack;
    if (track.conf < reqConf && !hasNightConf) {
      return { passed: false, reason: 'LOW_CONF' };
    }

    const pts = track.trajHistory;
    if (pts.length < 3) {
      return { passed: false, reason: 'WARMUP_TRACK' };
    }

    // --- STAGE 1: ANTI-STATIONARY (Net Displacement & Real Speed) ---
    if (config.enableMotionGate) {
      const first = pts[0];
      const last = pts[pts.length - 1];
      const netDispDiag = Math.hypot(last.cx - first.cx, last.cy - first.cy) / Math.max(1, diagLen);

      const stepSpeeds: number[] = [];
      for (let i = 0; i < pts.length; i++) {
        for (let j = i + 1; j < pts.length; j++) {
          const dt = pts[j].t - pts[i].t;
          if (dt >= 0.2) {
            const dNorm =
              Math.hypot(pts[j].cx - pts[i].cx, pts[j].cy - pts[i].cy) / Math.max(1, diagLen);
            stepSpeeds.push(dNorm / dt);
            break;
          }
        }
      }

      const peakSpeed = stepSpeeds.length > 0 ? Math.max(...stepSpeeds) : 0;
      track.peakSpeed = Math.round(peakSpeed * 10000) / 10000;
      track.netDisp = Math.round(netDispDiag * 10000) / 10000;

      const minNetDisp = isNight
        ? config.minNetDisplacementDiag * 0.78
        : config.minNetDisplacementDiag;
      const minPreSpeed = isNight
        ? config.minPreImpactSpeedDiag * 0.78
        : config.minPreImpactSpeedDiag;
      const minRoiMotion = isNight
        ? config.minRoiPixelMotion * 0.55
        : config.minRoiPixelMotion;

      if (
        netDispDiag < minNetDisp ||
        peakSpeed < minPreSpeed ||
        roiMotion < minRoiMotion
      ) {
        return { passed: false, reason: 'REJECTED_STATIONARY' };
      }
    }

    // --- STAGE 2: CRASH KINEMATICS (Reject Smooth Turns & Normal Cruising) ---
    if (!config.enableCrashKinematicsGate) {
      return { passed: true, reason: 'MOTION_VERIFIED' };
    }

    const segSpeeds: number[] = [];
    const headings: Array<{ t: number; deg: number }> = [];

    for (let i = 1; i < pts.length; i++) {
      const dt = Math.max(1e-3, pts[i].t - pts[i - 1].t);
      const dx = pts[i].cx - pts[i - 1].cx;
      const dy = pts[i].cy - pts[i - 1].cy;
      const dist = Math.hypot(dx, dy);
      const spd = dist / Math.max(1, diagLen) / dt;
      segSpeeds.push(spd);
      if (dist > 2.0) {
        headings.push({ t: pts[i].t, deg: (Math.atan2(dy, dx) * 180) / Math.PI });
      }
    }

    const preSpeed =
      segSpeeds.length >= 3
        ? percentile(segSpeeds.slice(0, -1), 85)
        : (segSpeeds[0] ?? 0);
    const postSpeed =
      segSpeeds.length >= 2
        ? mean(segSpeeds.slice(-2))
        : (segSpeeds[segSpeeds.length - 1] ?? 0);
    const speedDropRatio = preSpeed > 0 ? (preSpeed - postSpeed) / Math.max(1e-5, preSpeed) : 0;

    // Signature A: Impact Deceleration
    const hasImpactDecel =
      preSpeed >= config.minPreImpactSpeedDiag &&
      speedDropRatio >= config.minImpactSpeedDropRatio;

    // Signature B: Abrupt Trajectory Kink / Spin-Out
    let maxKinkDeg = 0;
    for (let i = 1; i < headings.length; i++) {
      if (headings[i].t - headings[i - 1].t <= 0.5) {
        const rawDiff = headings[i].deg - headings[i - 1].deg;
        const wrapped = (((rawDiff + 180) % 360) + 360) % 360 - 180;
        const absDiff = Math.abs(wrapped);
        if (absDiff > maxKinkDeg) {
          maxKinkDeg = absDiff;
        }
      }
    }
    const hasSpinout = maxKinkDeg >= config.minSpinoutAngleDeg && speedDropRatio >= 0.3;

    // Signature C: Fallen Rider / Aspect-Ratio Collapse
    const arList = pts.map((p) => p.bw / Math.max(1, p.bh));
    const firstHalf = arList.slice(0, Math.max(1, Math.floor(arList.length / 2)));
    const initialAr = median(firstHalf);
    const recentAr = mean(arList.slice(-2));
    const arJump = recentAr / Math.max(1e-4, initialAr);
    const reqArCollapse = isNight
      ? Math.max(1.25, config.minAspectRatioCollapse - 0.15)
      : config.minAspectRatioCollapse;
    const hasFallenCollapse =
      arJump >= reqArCollapse && speedDropRatio >= 0.25;

    // Signature D: Multi-Vehicle Convergence / Overlap
    let hasCollisionOverlap = false;
    for (const other of allTracks) {
      if (other.id === track.id) continue;
      if (computeIoUArr(track.bbox, other.bbox) >= config.minVehicleOverlapIou) {
        hasCollisionOverlap = true;
        break;
      }
    }

    if (hasImpactDecel) {
      return { passed: true, reason: `IMPACT_DECEL (drop=${Math.round(speedDropRatio * 100)}%)` };
    }
    if (hasSpinout) {
      return { passed: true, reason: `SPINOUT_KINK (${Math.round(maxKinkDeg)}deg)` };
    }
    if (hasFallenCollapse) {
      return { passed: true, reason: `FALLEN_COLLAPSE (ARx${arJump.toFixed(2)})` };
    }
    if (hasCollisionOverlap) {
      return { passed: true, reason: 'VEHICLE_COLLISION_IOU' };
    }
    if (isNight && (track.conf >= 0.38 || track.peakConf >= 0.42)) {
      return { passed: true, reason: 'NIGHT_IMPACT_HIGH_CONF' };
    }

    return { passed: false, reason: 'REJECTED_SMOOTH_TURN_OR_CRUISE' };
  }

  /**
   * LIMBAD v8.2 Track Matching + Post-Crash Hold & Re-Attach
   */
  private evaluateV8_1Tracks(
    detections: RawDetection[],
    timestampSec: number,
    vidW: number,
    vidH: number,
    isNight: boolean,
    config: DetectorConfig
  ): {
    confirmedBoxes: BoundingBox[];
    status: DetectionStatusLevel;
    accidentTrigger: AccidentTrigger | null;
  } {
    const diagLen = Math.hypot(vidW, vidH);

    const rawDets: Array<{
      xyxy: [number, number, number, number];
      clsName: string;
      classId: number;
      conf: number;
      involvedLabels: string[];
    }> = [];

    if (this.hasDirectAccidentClass) {
      for (const det of detections) {
        rawDets.push({
          xyxy: [
            Math.round(det.x1 * 100) / 100,
            Math.round(det.y1 * 100) / 100,
            Math.round(det.x2 * 100) / 100,
            Math.round(det.y2 * 100) / 100,
          ],
          clsName: det.label,
          classId: det.classId,
          conf: det.confidence,
          involvedLabels: [formatClassLabel(det.label)],
        });
      }
    } else {
      const matchedVehicleIds = new Set<number>();
      const assigned: Array<{ det: RawDetection; track: TrackedVehicle }> = [];

      for (const det of detections) {
        const cx = (det.x1 + det.x2) / 2;
        const cy = (det.y1 + det.y2) / 2;
        let bestTrack: TrackedVehicle | null = null;
        let bestScore = 0;

        for (const track of this.vehicleTracks) {
          if (matchedVehicleIds.has(track.trackId)) continue;
          if (track.label !== det.label) continue;

          const iou = computeIoU(det, track);
          const distNorm = Math.hypot(cx - track.cx, cy - track.cy) / Math.max(1, diagLen);
          const matchScore = iou * 0.7 + Math.max(0, 1 - distNorm * 8) * 0.3;

          if ((iou > 0.12 || distNorm < 0.08) && matchScore > bestScore) {
            bestScore = matchScore;
            bestTrack = track;
          }
        }

        if (bestTrack) {
          matchedVehicleIds.add(bestTrack.trackId);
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
          matchedVehicleIds.add(newTrack.trackId);
          assigned.push({ det, track: newTrack });
        }
      }

      for (const track of this.vehicleTracks) {
        if (!matchedVehicleIds.has(track.trackId)) {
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
          if (pairIou < config.minVehicleOverlapIou) continue;

          const aDecel =
            a.track.prevSpeedPxPerSec > 24 &&
            a.track.speedPxPerSec < a.track.prevSpeedPxPerSec * 0.65;
          const bDecel =
            b.track.prevSpeedPxPerSec > 24 &&
            b.track.speedPxPerSec < b.track.prevSpeedPxPerSec * 0.65;
          const hasKineticMotion =
            a.track.speedPxPerSec > 18 ||
            b.track.speedPxPerSec > 18 ||
            a.track.prevSpeedPxPerSec > 18 ||
            b.track.prevSpeedPxPerSec > 18;

          if (!hasKineticMotion && !aDecel && !bDecel && pairIou < 0.28) continue;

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
            const severityClass = pairIou >= 0.3 ? 'severe' : 'moderate';

            rawDets.push({
              xyxy: [ux1, uy1, ux2, uy2],
              clsName: severityClass,
              classId: a.det.classId,
              conf: impactConfidence,
              involvedLabels: [labelA, labelB],
            });
          }
        }
      }
    }

    // Prioritize IoU matching for already confirmed accident tracks
    const matchedTrkIndices = new Set<number>();
    const matchedDetIndices = new Set<number>();
    const pairs: Array<{ confirmedPriority: number; iou: number; ti: number; di: number }> = [];

    for (let ti = 0; ti < this.activeTracks.length; ti++) {
      const trk = this.activeTracks[ti];
      const minReqIou = trk.isConfirmed
        ? 0.1
        : isNight
          ? Math.min(0.12, config.persistenceIouMin)
          : config.persistenceIouMin;
      for (let di = 0; di < rawDets.length; di++) {
        const iou = computeIoUArr(trk.bbox, rawDets[di].xyxy);
        const distNorm = isNight ? boxCenterDistNorm(trk.bbox, rawDets[di].xyxy, diagLen) : 1;
        if (iou >= minReqIou || (isNight && distNorm <= 0.075)) {
          const matchScore = iou >= minReqIou ? iou : Math.max(0.05, 0.2 - distNorm);
          pairs.push({ confirmedPriority: trk.isConfirmed ? 1 : 0, iou: matchScore, ti, di });
        }
      }
    }
    pairs.sort((a, b) =>
      a.confirmedPriority !== b.confirmedPriority
        ? b.confirmedPriority - a.confirmedPriority
        : b.iou - a.iou
    );

    const alpha = config.bboxSmoothingAlpha;
    for (const { ti, di } of pairs) {
      if (matchedTrkIndices.has(ti) || matchedDetIndices.has(di)) continue;
      matchedTrkIndices.add(ti);
      matchedDetIndices.add(di);

      const trk = this.activeTracks[ti];
      const det = rawDets[di];
      trk.bbox = smoothBbox(trk.bbox, det.xyxy, alpha);
      trk.clsName = det.clsName;
      trk.classId = det.classId;
      trk.conf = det.conf;
      trk.peakConf = Math.max(trk.peakConf, det.conf);
      trk.involvedLabels = det.involvedLabels;
      trk.missed = 0;
      trk.lastSeenSec = timestampSec;
    }

    // New detections: check confirmedAccidentZones for Post-Crash Re-Attach
    for (let di = 0; di < rawDets.length; di++) {
      if (!matchedDetIndices.has(di)) {
        const det = rawDets[di];
        let reattachedZone: ConfirmedAccidentZone | null = null;

        for (const zone of this.confirmedAccidentZones) {
          if (timestampSec - zone.lastSeenSec <= config.postCrashHoldSeconds) {
            const iouZ = computeIoUArr(zone.bbox, det.xyxy);
            const distZ = boxCenterDistNorm(zone.bbox, det.xyxy, diagLen);
            if (iouZ >= config.postCrashReattachIou || distZ <= 0.12) {
              reattachedZone = zone;
              break;
            }
          }
        }

        this.activeTracks.push({
          id: reattachedZone ? reattachedZone.trackId : this.nextTrackId++,
          bbox: [...det.xyxy],
          clsName: det.clsName,
          classId: det.classId,
          conf: det.conf,
          peakConf: det.conf,
          streak: reattachedZone ? config.consecutiveFramesRequired : 0,
          missed: 0,
          lastSeenSec: timestampSec,
          isConfirmed: Boolean(reattachedZone),
          statusTag: reattachedZone ? reattachedZone.crashReason : 'WARMUP_TRACK',
          crashReason: reattachedZone ? reattachedZone.crashReason : '',
          peakSpeed: 0,
          netDisp: 0,
          trajHistory: [],
          involvedLabels: det.involvedLabels,
        });
      }
    }

    const survivingTracks: LimbadV8_2Track[] = [];
    for (let ti = 0; ti < this.activeTracks.length; ti++) {
      const trk = this.activeTracks[ti];
      if (!matchedTrkIndices.has(ti)) {
        trk.missed += 1;
        if (trk.isConfirmed) {
          if (timestampSec - trk.lastSeenSec > config.postCrashHoldSeconds) {
            continue;
          }
        } else if (trk.missed > config.maxMissedFrames) {
          continue;
        }
      }

      const [x1, y1, x2, y2] = trk.bbox;
      const cx = 0.5 * (x1 + x2);
      const cy = 0.5 * (y1 + y2);
      const bw = Math.max(1, x2 - x1);
      const bh = Math.max(1, y2 - y1);

      trk.trajHistory.push({ t: timestampSec, cx, cy, bw, bh });
      while (
        trk.trajHistory.length > 3 &&
        timestampSec - trk.trajHistory[0].t > config.motionHistorySeconds
      ) {
        trk.trajHistory.shift();
      }

      const roiMotion = this.computeRoiPeakMotion(trk.bbox, vidW, vidH);
      const { passed, reason } = this.evaluateTrackPhysics(
        trk,
        this.activeTracks,
        diagLen,
        roiMotion,
        isNight,
        config
      );
      trk.statusTag = reason;

      const requiredStreak = isNight
        ? Math.max(2, config.consecutiveFramesRequired - 1)
        : config.consecutiveFramesRequired;

      if (passed) {
        trk.streak += 1;
        if (trk.streak >= requiredStreak) {
          trk.isConfirmed = true;
          trk.crashReason = reason;

          const existingZone = this.confirmedAccidentZones.find((z) => z.trackId === trk.id);
          if (existingZone) {
            existingZone.bbox = [...trk.bbox];
            existingZone.lastSeenSec = timestampSec;
          } else {
            this.confirmedAccidentZones.push({
              trackId: trk.id,
              bbox: [...trk.bbox],
              crashReason: reason,
              lastSeenSec: timestampSec,
            });
          }
        }
      } else {
        if (!trk.isConfirmed) {
          trk.streak = Math.max(0, trk.streak - 1);
        }
        if (reason === 'REJECTED_STATIONARY') {
          this.rejectedStationaryCandidates += 1;
        } else if (reason === 'REJECTED_SMOOTH_TURN_OR_CRUISE') {
          this.rejectedTurningOrCruiseCandidates += 1;
        }
      }

      survivingTracks.push(trk);
    }

    this.activeTracks = survivingTracks;

    const confirmedNow = this.activeTracks.filter((t) => t.isConfirmed);
    if (confirmedNow.length === 0) {
      return {
        confirmedBoxes: [],
        status: 'Normal',
        accidentTrigger: null,
      };
    }

    const bestTrk = confirmedNow.reduce((best, cur) =>
      cur.peakConf > best.peakConf ? cur : best
    );

    const confirmedBoxes: BoundingBox[] = confirmedNow.map((trk) => ({
      id: `acc-${trk.id}`,
      trackId: trk.id,
      x1: trk.bbox[0],
      y1: trk.bbox[1],
      x2: trk.bbox[2],
      y2: trk.bbox[3],
      confidence: trk.missed === 0 ? trk.conf : trk.peakConf,
      classId: trk.classId,
      label: trk.clsName,
      isAccidentInvolved: true,
      isDirectAccidentClass: true,
    }));

    const trigger: AccidentTrigger = {
      className: bestTrk.clsName,
      confidence: bestTrk.peakConf,
      reason:
        bestTrk.crashReason ||
        `Accident (${bestTrk.clsName}) ${(bestTrk.peakConf * 100).toFixed(1)}%`,
      bboxXyxy: bestTrk.bbox,
      collisionBox: {
        x1: bestTrk.bbox[0],
        y1: bestTrk.bbox[1],
        x2: bestTrk.bbox[2],
        y2: bestTrk.bbox[3],
      },
      involvedLabels: bestTrk.involvedLabels,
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
  cameraLocation = 'CCTV Traffic Node 01',
  frameIndex = 0,
  clearBackground = true
): void {
  if (clearBackground) {
    ctx.clearRect(0, 0, width, height);
  }

  const isAccident = status === 'Accident';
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

  if (!isAccident || confirmedBoxes.length === 0) return;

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
