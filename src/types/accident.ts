export interface BoundingBox {
  id: string;
  trackId: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  confidence: number;
  classId: number;
  label: string;
  isAccidentInvolved: boolean;
  isDirectAccidentClass: boolean;
}

export type DetectionStatusLevel = 'Normal' | 'Accident';

export interface AccidentTrigger {
  className: string;
  confidence: number;
  reason: string;
  bboxXyxy: [number, number, number, number];
  collisionBox: { x1: number; y1: number; x2: number; y2: number };
  involvedLabels: string[];
}

export interface FrameInferenceResult {
  frameIndex: number;
  confirmedBoxes: BoundingBox[];
  status: DetectionStatusLevel;
  accidentDetected: boolean;
  accidentTrigger: AccidentTrigger | null;
  highestRawConfidence: number;
  isNight: boolean;
  meanLuma: number;
  rejectedStationaryCandidates: number;
  rejectedTurningOrCruiseCandidates: number;
  inferenceMs: number;
  timestampSec: number;
}

export interface IncidentLogEntry {
  id: string;
  incidentId: string;
  videoName: string;
  frameIndex: number;
  videoTimestampSec: number;
  videoTimestampFormatted: string;
  detectedAtIso: string;
  detectedAtFormatted: string;
  className: string;
  bboxXyxy: [number, number, number, number];
  location: string;
  confidence: number;
  snapshotDataUrl?: string;
}

export interface DetectorConfig {
  enableNightClahe: boolean;
  nightLumaThreshold: number;
  claheClipLimit: number;
  claheGridSize: [number, number];
  confTriggerDay: number;
  confTriggerNight: number;
  confTrack: number;
  iouThreshold: number;
  consecutiveFramesRequired: number;
  persistenceIouMin: number;
  maxMissedFrames: number;
  postCrashHoldSeconds: number;
  postCrashReattachIou: number;
  bboxSmoothingAlpha: number;
  enableMotionGate: boolean;
  motionHistorySeconds: number;
  minNetDisplacementDiag: number;
  minPreImpactSpeedDiag: number;
  minRoiPixelMotion: number;
  enableCrashKinematicsGate: boolean;
  minImpactSpeedDropRatio: number;
  minSpinoutAngleDeg: number;
  minAspectRatioCollapse: number;
  minVehicleOverlapIou: number;
  cooldownSeconds: number;
  targetFps: number;
  cameraLocation: string;
}

export type ModelStatus =
  | { state: 'idle' }
  | { state: 'loading'; progressText: string; percent: number }
  | {
      state: 'ready';
      modelName: string;
      inputShape: string;
      outputShape: string;
      executionProvider: 'webgpu' | 'wasm';
      classesCount: number;
      hasDirectAccidentClass: boolean;
    }
  | { state: 'error'; message: string };
