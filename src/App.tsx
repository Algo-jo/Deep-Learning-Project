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
  DetectorConfig,
  FrameInferenceResult,
  IncidentLogEntry,
  ModelStatus,
} from './types/accident';
import { playEmergencyAlertTone } from './utils/alerting';

const INCIDENTS_STORAGE_KEY = 'roadwatch_incident_logs_v2';

// Aligned with Traffic_Accident_Video_Analytics_Dynamic_v8.1 (Anti-Stationary & Crash Kinematics)
const DEFAULT_DETECTOR_CONFIG: DetectorConfig = {
  enableNightClahe: true,
  nightLumaThreshold: 88.0,
  claheClipLimit: 2.6,
  claheGridSize: [8, 8],
  confTriggerDay: 0.46,
  confTriggerNight: 0.32,
  confTrack: 0.22,
  iouThreshold: 0.45,
  consecutiveFramesRequired: 4,
  persistenceIouMin: 0.22,
  maxMissedFrames: 10,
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
  targetFps: 8,
  cameraLocation: 'CCTV Traffic Node 01',
};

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
    // Ignore storage quota failure
  }
}

function generateIncidentId(now: Date): string {
  const pad = (n: number) => String(n).padStart(2, '0');
  const datePart = `${now.getUTCFullYear()}${pad(now.getUTCMonth() + 1)}${pad(now.getUTCDate())}`;
  const timePart = `${pad(now.getUTCHours())}${pad(now.getUTCMinutes())}${pad(now.getUTCSeconds())}`;
  const hexPart = Math.random().toString(16).slice(2, 6).toUpperCase().padEnd(4, '0');
  return `INC-${datePart}-${timePart}-${hexPart}`;
}

function seekVideoAndWait(video: HTMLVideoElement, targetTime: number): Promise<void> {
  return new Promise((resolve) => {
    if (Math.abs(video.currentTime - targetTime) < 0.005) {
      resolve();
      return;
    }

    let settled = false;
    const done = () => {
      if (settled) return;
      settled = true;
      video.removeEventListener('seeked', done);
      window.clearTimeout(timerId);
      resolve();
    };

    const timerId = window.setTimeout(done, 1200);
    video.addEventListener('seeked', done, { once: true });
    video.currentTime = targetTime;
  });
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
    (frameResult: FrameInferenceResult, trigger: AccidentTrigger) => {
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
      };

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

      const ctx = canvas.getContext('2d');
      if (ctx) {
        drawDetectionsOnCanvas(
          ctx,
          canvas.width,
          canvas.height,
          result.confirmedBoxes,
          result.status,
          DEFAULT_DETECTOR_CONFIG.cameraLocation,
          result.frameIndex
        );
      }

      if (result.accidentDetected && result.accidentTrigger) {
        recordAccidentIncident(result, result.accidentTrigger);
      }

      return result;
    } catch {
      return null;
    } finally {
      inferenceBusyRef.current = false;
    }
  }, [recordAccidentIncident]);

  useEffect(() => {
    if (!isPlaying) return;

    const video = videoRef.current;
    if (!video) {
      setIsPlaying(false);
      return;
    }

    let cancelled = false;

    const runPrecisionLoop = async () => {
      video.pause();
      while (!cancelled) {
        const dur = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 0;
        const stepSec = 1 / Math.max(4, DEFAULT_DETECTOR_CONFIG.targetFps);

        setCurrentTimeSec(video.currentTime);
        await runSingleFrameInference();

        if (cancelled) break;

        if (dur > 0 && video.currentTime >= dur - 0.03) {
          setIsPlaying(false);
          break;
        }

        const nextTime =
          dur > 0 ? Math.min(dur, video.currentTime + stepSec) : video.currentTime + stepSec;
        await seekVideoAndWait(video, nextTime);

        if (cancelled) break;
        await new Promise((r) => window.setTimeout(r, 0));
      }
    };

    runPrecisionLoop();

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
          'Normal',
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

  const handleSeek = (timeSec: number) => {
    const video = videoRef.current;
    if (!video) return;
    video.currentTime = timeSec;
    setCurrentTimeSec(timeSec);
    engineRef.current?.resetTracker();
    window.setTimeout(() => {
      runSingleFrameInference();
    }, 60);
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
    setActiveAlert(null);
    setCurrentTimeSec(0);
    setDurationSec(0);
    pendingAutoPlayRef.current = false;
    sourceFileRef.current = null;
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
        <div className="mx-auto flex max-w-7xl items-center justify-between gap-8 px-6 py-3.5 pr-12 sm:pr-14">
          <button
            type="button"
            onClick={openDetectorPage}
            className="text-lg font-bold tracking-tight text-white whitespace-nowrap shrink-0 cursor-pointer"
          >
            RoadWatch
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
            onDismissAlert={() => setActiveAlert(null)}
            onVideoMetadataLoaded={handleVideoMetadataLoaded}
            onVideoError={handleVideoError}
            onVideoEnded={() => setIsPlaying(false)}
          />
        </div>

        {activePage === 'logs' && (
          <IncidentLogsPage
            incidents={incidents}
            onBackToDetector={openDetectorPage}
            onDeleteIncident={(id) =>
              setIncidents((prev) => prev.filter((item) => item.id !== id))
            }
            onDeleteVideoGroup={(targetVideoName) =>
              setIncidents((prev) => prev.filter((item) => item.videoName !== targetVideoName))
            }
            onClearAll={() => {
              setIncidents([]);
              setActiveAlert(null);
            }}
          />
        )}
      </main>
    </div>
  );
}
