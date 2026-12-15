import React, { useCallback, useEffect, useRef, useState } from 'react';
import { IncidentLogsPage } from './components/IncidentLogsPage';
import { VideoDetectionStage } from './components/VideoDetectionStage';
import {
  AccidentDetectorEngine,
  DEFAULT_ONNX_MODEL_URL,
  drawDetectionsOnCanvas,
  formatVideoTimestamp,
} from './engine/onnxDetector';
import type {
  AccidentTrigger,
  BoundingBox,
  DetectorConfig,
  FrameInferenceResult,
  IncidentLogEntry,
  ModelStatus,
} from './types/accident';
import { playEmergencyAlertTone } from './utils/alerting';

const INCIDENTS_STORAGE_KEY = 'roadwatch_incident_logs_v2';

// Aligned with Traffic_Accident_Video_Analytics_Dynamic_v8.2 (Post-Crash Hold & Re-Attach)
const DEFAULT_DETECTOR_CONFIG: DetectorConfig = {
  enableNightClahe: true,
  nightLumaThreshold: 112.0,
  claheClipLimit: 3.2,
  claheGridSize: [8, 8],
  confTriggerDay: 0.46,
  confTriggerNight: 0.24,
  confTrack: 0.12,
  iouThreshold: 0.45,
  consecutiveFramesRequired: 3,
  persistenceIouMin: 0.18,
  maxMissedFrames: 16,
  postCrashHoldSeconds: 10.0,
  postCrashReattachIou: 0.2,
  bboxSmoothingAlpha: 0.55,
  enableMotionGate: true,
  motionHistorySeconds: 2.5,
  minNetDisplacementDiag: 0.045,
  minPreImpactSpeedDiag: 0.065,
  minRoiPixelMotion: 3.2,
  enableCrashKinematicsGate: true,
  minImpactSpeedDropRatio: 0.52,
  minSpinoutAngleDeg: 55.0,
  minAspectRatioCollapse: 1.45,
  minVehicleOverlapIou: 0.15,
  cooldownSeconds: 15.0,
  targetFps: 12,
  cameraLocation: 'CCTV Traffic Node 01',
};

function seekVideoAndWait(
  video: HTMLVideoElement,
  targetTime: number,
  timeoutMs = 700
): Promise<void> {
  return new Promise((resolve) => {
    if (Math.abs(video.currentTime - targetTime) < 0.002 && video.readyState >= 2) {
      resolve();
      return;
    }

    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      window.clearTimeout(timer);
      video.removeEventListener('seeked', onSeeked);
      resolve();
    };

    const onSeeked = () => finish();
    const timer = window.setTimeout(finish, timeoutMs);

    video.addEventListener('seeked', onSeeked, { once: true });
    video.currentTime = targetTime;
  });
}

function loadStoredIncidents(): IncidentLogEntry[] {
  try {
    const raw = localStorage.getItem(INCIDENTS_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function saveStoredIncidents(items: IncidentLogEntry[]): void {
  try {
    localStorage.setItem(INCIDENTS_STORAGE_KEY, JSON.stringify(items));
  } catch {
    // Fallback if snapshots exceed localStorage quota: keep latest 10 snapshots and strip older ones
    try {
      const trimmed = items.map((item, idx) =>
        idx < 10 ? item : { ...item, snapshotDataUrl: undefined }
      );
      localStorage.setItem(INCIDENTS_STORAGE_KEY, JSON.stringify(trimmed));
    } catch {
      // Ignore storage quota failure
    }
  }
}

function captureIncidentSnapshot(
  video: HTMLVideoElement,
  confirmedBoxes: BoundingBox[],
  cameraLocation: string,
  frameIndex: number
): string | undefined {
  try {
    const srcW = video.videoWidth || 640;
    const srcH = video.videoHeight || 360;
    const scale = Math.min(1, 960 / Math.max(1, srcW));
    const dstW = Math.max(1, Math.round(srcW * scale));
    const dstH = Math.max(1, Math.round(srcH * scale));

    const snapCanvas = document.createElement('canvas');
    snapCanvas.width = dstW;
    snapCanvas.height = dstH;
    const ctx = snapCanvas.getContext('2d');
    if (!ctx) return undefined;

    ctx.drawImage(video, 0, 0, dstW, dstH);

    const scaledBoxes: BoundingBox[] = confirmedBoxes.map((b) => ({
      ...b,
      x1: b.x1 * scale,
      y1: b.y1 * scale,
      x2: b.x2 * scale,
      y2: b.y2 * scale,
    }));

    drawDetectionsOnCanvas(
      ctx,
      dstW,
      dstH,
      scaledBoxes,
      'Accident',
      cameraLocation,
      frameIndex,
      false
    );

    return snapCanvas.toDataURL('image/jpeg', 0.72);
  } catch {
    return undefined;
  }
}

function generateIncidentId(now: Date): string {
  const pad = (n: number) => String(n).padStart(2, '0');
  const datePart = `${now.getUTCFullYear()}${pad(now.getUTCMonth() + 1)}${pad(now.getUTCDate())}`;
  const timePart = `${pad(now.getUTCHours())}${pad(now.getUTCMinutes())}${pad(now.getUTCSeconds())}`;
  const hexPart = Math.random().toString(16).slice(2, 6).toUpperCase().padEnd(4, '0');
  return `INC-${datePart}-${timePart}-${hexPart}`;
}

export default function App() {
  const engineRef = useRef<AccidentDetectorEngine | null>(null);
  if (!engineRef.current) {
    engineRef.current = new AccidentDetectorEngine();
  }

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const sourceFileRef = useRef<File | null>(null);
  const transcodeAttemptedRef = useRef<boolean>(false);
  const lastLoggedVideoTimeRef = useRef<number>(-999);
  const lastRealAlertMsRef = useRef<number>(0);
  const inferenceBusyRef = useRef<boolean>(false);
  const pendingAutoPlayRef = useRef<boolean>(false);

  const [modelStatus, setModelStatus] = useState<ModelStatus>({ state: 'idle' });
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [videoName, setVideoName] = useState<string>('');
  const [isTranscoding, setIsTranscoding] = useState<boolean>(false);
  const [transcodeError, setTranscodeError] = useState<string | null>(null);

  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [currentTimeSec, setCurrentTimeSec] = useState<number>(0);
  const [durationSec, setDurationSec] = useState<number>(0);
  const [activeAlert, setActiveAlert] = useState<AccidentTrigger | null>(null);

  const [incidents, setIncidents] = useState<IncidentLogEntry[]>(() => loadStoredIncidents());
  const [activePage, setActivePage] = useState<'detector' | 'logs'>('detector');

  const videoNameRef = useRef(videoName);
  videoNameRef.current = videoName;

  const modelStatusRef = useRef(modelStatus);
  modelStatusRef.current = modelStatus;

  const activeAlertRef = useRef<AccidentTrigger | null>(activeAlert);
  activeAlertRef.current = activeAlert;

  const lastFrameIndexRef = useRef<number>(0);

  useEffect(() => {
    saveStoredIncidents(incidents);
  }, [incidents]);

  const loadDefaultOnnxModel = useCallback(() => {
    engineRef.current?.loadModelFromUrl(DEFAULT_ONNX_MODEL_URL, setModelStatus).catch(() => {});
  }, []);

  const handleOnnxFileSelected = useCallback((file: File) => {
    engineRef.current?.loadModelFromFile(file, setModelStatus).catch(() => {});
  }, []);

  useEffect(() => {
    loadDefaultOnnxModel();
  }, [loadDefaultOnnxModel]);

  useEffect(() => {
    if (modelStatus.state === 'ready' && pendingAutoPlayRef.current && videoRef.current) {
      pendingAutoPlayRef.current = false;
      setIsPlaying(true);
    }
  }, [modelStatus.state]);

  useEffect(() => {
    return () => {
      if (videoUrl) {
        URL.revokeObjectURL(videoUrl);
      }
    };
  }, [videoUrl]);

  const recordAccidentIncident = useCallback(
    (
      frameResult: FrameInferenceResult,
      trigger: AccidentTrigger,
      snapshotDataUrl?: string
    ) => {
      const cfg = DEFAULT_DETECTOR_CONFIG;
      const nowMs = Date.now();
      const cooldownSec = cfg.cooldownSeconds;

      const videoDiff = Math.abs(frameResult.timestampSec - lastLoggedVideoTimeRef.current);
      const wallDiffSec = (nowMs - lastRealAlertMsRef.current) / 1000;
      if (videoDiff < cooldownSec && wallDiffSec < cooldownSec) {
        return;
      }

      lastLoggedVideoTimeRef.current = frameResult.timestampSec;
      lastRealAlertMsRef.current = nowMs;

      const nowDate = new Date(nowMs);
      const incidentId = generateIncidentId(nowDate);
      const formattedNow = nowDate.toLocaleString('en-US', {
        day: '2-digit',
        month: 'short',
        year: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
      });

      const newEntry: IncidentLogEntry = {
        id: `${incidentId}-${Math.random().toString(36).slice(2, 6)}`,
        incidentId,
        videoName: videoNameRef.current || 'uploaded_video.mp4',
        frameIndex: frameResult.frameIndex,
        videoTimestampSec: Number(frameResult.timestampSec.toFixed(2)),
        videoTimestampFormatted: formatVideoTimestamp(frameResult.timestampSec),
        detectedAtIso: nowDate.toISOString(),
        detectedAtFormatted: formattedNow,
        className: trigger.className,
        bboxXyxy: trigger.bboxXyxy,
        location: cfg.cameraLocation,
        confidence: trigger.confidence,
        snapshotDataUrl,
      };

      activeAlertRef.current = trigger;
      setActiveAlert(trigger);
      setIncidents((prev) => [newEntry, ...prev]);
      playEmergencyAlertTone();
    },
    []
  );

  const run_accident_detector = useCallback(
    (file: File) => {
      if (videoUrl) {
        URL.revokeObjectURL(videoUrl);
      }

      sourceFileRef.current = file;
      transcodeAttemptedRef.current = false;
      lastLoggedVideoTimeRef.current = -999;
      lastRealAlertMsRef.current = 0;
      pendingAutoPlayRef.current = false;

      engineRef.current?.resetTracker();
      setIsPlaying(false);
      setTranscodeError(null);
      setIsTranscoding(false);
      setActiveAlert(null);
      setCurrentTimeSec(0);
      setDurationSec(0);
      setVideoName(file.name);

      const objectUrl = URL.createObjectURL(file);
      setVideoUrl(objectUrl);
    },
    [videoUrl]
  );

  const handleVideoError = useCallback(async () => {
    const file = sourceFileRef.current;
    if (!file || transcodeAttemptedRef.current) {
      setTranscodeError('Video format or codec is not supported in this browser.');
      setVideoUrl(null);
      return;
    }

    transcodeAttemptedRef.current = true;
    setIsTranscoding(true);
    setTranscodeError(null);

    try {
      const resp = await fetch('/api/transcode', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/octet-stream',
          'x-filename': file.name,
        },
        body: file,
      });

      if (!resp.ok) {
        const errJson = (await resp.json().catch(() => ({}))) as { error?: string };
        throw new Error(errJson.error || `HTTP ${resp.status}`);
      }

      const mp4Blob = await resp.blob();
      if (videoUrl) {
        URL.revokeObjectURL(videoUrl);
      }
      const playableUrl = URL.createObjectURL(mp4Blob);
      setVideoUrl(playableUrl);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to convert video.';
      setTranscodeError(msg);
      setVideoUrl(null);
    } finally {
      setIsTranscoding(false);
    }
  }, [videoUrl]);

  const runSingleFrameInference = useCallback(async (): Promise<FrameInferenceResult | null> => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const engine = engineRef.current;

    if (!video || !canvas || !engine || !engine.isReady()) return null;
    if (video.readyState < 2 || video.videoWidth === 0) return null;
    if (inferenceBusyRef.current) return null;

    inferenceBusyRef.current = true;
    try {
      if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
      }

      const result = await engine.runAccidentDetectorFrame(video, DEFAULT_DETECTOR_CONFIG);
      lastFrameIndexRef.current = result.frameIndex;

      if (result.accidentDetected && result.accidentTrigger) {
        const snapshotDataUrl = captureIncidentSnapshot(
          video,
          result.confirmedBoxes,
          DEFAULT_DETECTOR_CONFIG.cameraLocation,
          result.frameIndex
        );
        recordAccidentIncident(result, result.accidentTrigger, snapshotDataUrl);
      }

      // Keep STATUS: ACCIDENT red latched while Emergency Alert is visible; return to green only when dismissed via (X)
      const isAlertLatched = activeAlertRef.current !== null;
      const effectiveStatus = isAlertLatched ? 'Accident' : 'Normal';
      const boxesToRender = isAlertLatched ? result.confirmedBoxes : [];

      const ctx = canvas.getContext('2d');
      if (ctx) {
        drawDetectionsOnCanvas(
          ctx,
          canvas.width,
          canvas.height,
          boxesToRender,
          effectiveStatus,
          DEFAULT_DETECTOR_CONFIG.cameraLocation,
          result.frameIndex
        );
      }

      return result;
    } catch {
      return null;
    } finally {
      inferenceBusyRef.current = false;
    }
  }, [recordAccidentIncident]);

  useEffect(() => {
    const video = videoRef.current;
    if (!isPlaying) {
      if (video && !video.paused) {
        video.pause();
      }
      return;
    }

    if (!video) {
      setIsPlaying(false);
      return;
    }

    let cancelled = false;
    const stepSec = 1 / DEFAULT_DETECTOR_CONFIG.targetFps;

    const runPrecisionLoop = async () => {
      if (!video.paused) {
        video.pause();
      }

      if (video.readyState < 2) {
        await new Promise<void>((resolve) => {
          const timer = window.setTimeout(resolve, 600);
          video.addEventListener(
            'loadeddata',
            () => {
              window.clearTimeout(timer);
              resolve();
            },
            { once: true }
          );
        });
      }

      while (!cancelled) {
        if (video.readyState >= 2) {
          await runSingleFrameInference();
        }
        if (cancelled) break;

        const curTime = video.currentTime;
        setCurrentTimeSec(curTime);

        const dur = Number.isFinite(video.duration) ? video.duration : 0;
        const nextTime = curTime + stepSec;
        if (dur > 0 && nextTime >= dur - 0.01) {
          setIsPlaying(false);
          break;
        }

        await seekVideoAndWait(video, nextTime);
        if (cancelled) break;

        await new Promise<void>((resolve) => window.requestAnimationFrame(() => resolve()));
      }
    };

    void runPrecisionLoop();

    return () => {
      cancelled = true;
    };
  }, [isPlaying, runSingleFrameInference]);

  const handleVideoMetadataLoaded = () => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video) return;
    setDurationSec(video.duration || 0);

    if (canvas && video.videoWidth > 0 && video.videoHeight > 0) {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      const ctx = canvas.getContext('2d');
      if (ctx) {
        drawDetectionsOnCanvas(
          ctx,
          canvas.width,
          canvas.height,
          [],
          activeAlertRef.current ? 'Accident' : 'Normal',
          DEFAULT_DETECTOR_CONFIG.cameraLocation,
          0
        );
      }
    }

    if (modelStatusRef.current.state === 'ready') {
      pendingAutoPlayRef.current = false;
      setIsPlaying(true);
    } else {
      pendingAutoPlayRef.current = true;
    }
  };

  const handleTogglePlay = () => {
    const video = videoRef.current;
    if (!video || modelStatus.state !== 'ready') return;

    if (isPlaying) {
      video.pause();
      setIsPlaying(false);
      return;
    }

    const dur = Number.isFinite(video.duration) ? video.duration : 0;
    if (dur > 0 && video.currentTime >= dur - 0.05) {
      video.currentTime = 0;
      setCurrentTimeSec(0);
      engineRef.current?.resetTracker();
    }
    setIsPlaying(true);
  };

  const handleSeek = async (timeSec: number) => {
    const video = videoRef.current;
    if (!video) return;
    engineRef.current?.resetTracker();
    setCurrentTimeSec(timeSec);
    await seekVideoAndWait(video, timeSec);
    await runSingleFrameInference();
  };

  const handleClearVideo = () => {
    if (videoRef.current) {
      videoRef.current.pause();
    }
    if (videoUrl) {
      URL.revokeObjectURL(videoUrl);
    }
    setVideoUrl(null);
    setVideoName('');
    setIsPlaying(false);
    activeAlertRef.current = null;
    setActiveAlert(null);
    setCurrentTimeSec(0);
    setDurationSec(0);
    pendingAutoPlayRef.current = false;
    sourceFileRef.current = null;
  };

  const handleDismissAlert = () => {
    activeAlertRef.current = null;
    setActiveAlert(null);
    engineRef.current?.clearConfirmedLocks();
    const canvas = canvasRef.current;
    if (canvas) {
      const ctx = canvas.getContext('2d');
      if (ctx) {
        drawDetectionsOnCanvas(
          ctx,
          canvas.width,
          canvas.height,
          [],
          'Normal',
          DEFAULT_DETECTOR_CONFIG.cameraLocation,
          lastFrameIndexRef.current
        );
      }
    }
  };

  const openLogsPage = () => {
    if (videoRef.current && !videoRef.current.paused) {
      videoRef.current.pause();
    }
    setIsPlaying(false);
    setActivePage('logs');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const openDetectorPage = () => {
    setActivePage('detector');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  return (
    <div className="min-h-screen bg-[#0B0F17] text-slate-100">
      <header className="sticky top-0 z-30 border-b border-slate-800/90 bg-[#0B0F17]/95 backdrop-blur">
        <div className="mx-auto flex max-w-7xl items-center justify-between gap-4 px-6 py-3.5 pr-12 sm:pr-14">
          <button
            type="button"
            onClick={openDetectorPage}
            className="text-left text-sm sm:text-base font-bold tracking-tight text-white hover:text-red-400 transition-colors cursor-pointer"
          >
            S.T.R.I.D.E: Smart Traffic Response &amp; Incident Detection Engine
          </button>

          <div className="flex items-center shrink-0">
            <button
              type="button"
              onClick={openLogsPage}
              className={`inline-flex items-center rounded-lg border px-4 py-2 text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activePage === 'logs'
                  ? 'border-red-500/60 bg-red-600/15 text-white'
                  : 'border-slate-700 bg-[#182235] text-slate-100 hover:bg-slate-800'
              }`}
            >
              Incident Log
            </button>
          </div>
        </div>
      </header>

      {/* Floating Right-Edge Incident Log Button */}
      {activePage === 'detector' && (
        <button
          type="button"
          onClick={openLogsPage}
          aria-label="Open incident log page on the right"
          className="fixed right-0 top-1/2 z-30 -translate-y-1/2 flex items-center justify-center rounded-l-xl border border-r-0 border-slate-700 bg-[#141C2B] px-2.5 py-4 text-xs font-medium text-slate-200 shadow-xl hover:bg-[#1B2538] transition-colors cursor-pointer"
        >
          <span className="[writing-mode:vertical-rl] rotate-180 tracking-wide whitespace-nowrap">
            Incident Log
          </span>
        </button>
      )}

      <main className="mx-auto max-w-7xl px-6 py-8 pr-12 sm:pr-14">
        <div className={activePage === 'detector' ? 'block' : 'hidden'}>
          <VideoDetectionStage
            videoUrl={videoUrl}
            videoName={videoName}
            isTranscoding={isTranscoding}
            transcodeError={transcodeError}
            modelStatus={modelStatus}
            onRetryModelLoad={loadDefaultOnnxModel}
            onOnnxFileSelected={handleOnnxFileSelected}
            onVideoFileSelected={run_accident_detector}
            onClearVideo={handleClearVideo}
            videoRef={videoRef}
            canvasRef={canvasRef}
            isPlaying={isPlaying}
            currentTimeSec={currentTimeSec}
            durationSec={durationSec}
            activeAlert={activeAlert}
            onTogglePlay={handleTogglePlay}
            onSeek={handleSeek}
            onDismissAlert={handleDismissAlert}
            onVideoMetadataLoaded={handleVideoMetadataLoaded}
            onVideoError={handleVideoError}
            onVideoEnded={() => setIsPlaying(false)}
          />
        </div>

        {activePage === 'logs' && (
          <IncidentLogsPage
            incidents={incidents}
            onDeleteIncident={(id) =>
              setIncidents((prev) => prev.filter((item) => item.id !== id))
            }
            onDeleteVideoGroup={(targetVideoName) =>
              setIncidents((prev) => prev.filter((item) => item.videoName !== targetVideoName))
            }
            onClearAll={() => {
              setIncidents([]);
              activeAlertRef.current = null;
              setActiveAlert(null);
            }}
          />
        )}
      </main>
    </div>
  );
}
