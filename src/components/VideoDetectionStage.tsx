import React, { useRef, useState } from 'react';
import {
  AlertTriangle,
  FileUp,
  FileVideo,
  Pause,
  Play,
  Upload,
  X,
} from 'lucide-react';
import type { AccidentTrigger, ModelStatus } from '../types/accident';

interface VideoDetectionStageProps {
  videoUrl: string | null;
  videoName: string;
  isTranscoding: boolean;
  transcodeError: string | null;
  modelStatus: ModelStatus;
  onRetryModelLoad: () => void;
  onOnnxFileSelected: (file: File) => void;
  onVideoFileSelected: (file: File) => void;
  onClearVideo: () => void;
  videoRef: React.RefObject<HTMLVideoElement | null>;
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  isPlaying: boolean;
  currentTimeSec: number;
  durationSec: number;
  activeAlert: AccidentTrigger | null;
  onTogglePlay: () => void;
  onSeek: (timeSec: number) => void;
  onDismissAlert: () => void;
  onVideoMetadataLoaded: () => void;
  onVideoError: () => void;
  onVideoEnded: () => void;
}

export function VideoDetectionStage({
  videoUrl,
  videoName,
  isTranscoding,
  transcodeError,
  modelStatus,
  onRetryModelLoad,
  onOnnxFileSelected,
  onVideoFileSelected,
  onClearVideo,
  videoRef,
  canvasRef,
  isPlaying,
  currentTimeSec,
  durationSec,
  activeAlert,
  onTogglePlay,
  onSeek,
  onDismissAlert,
  onVideoMetadataLoaded,
  onVideoError,
  onVideoEnded,
}: VideoDetectionStageProps) {
  const videoInputRef = useRef<HTMLInputElement>(null);
  const onnxInputRef = useRef<HTMLInputElement>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [videoDims, setVideoDims] = useState<{ w: number; h: number }>({ w: 16, h: 9 });

  const handleDragOver = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(true);
  };

  const handleDragLeave = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      if (file.name.toLowerCase().endsWith('.onnx')) {
        onOnnxFileSelected(file);
      } else {
        onVideoFileSelected(file);
      }
    }
  };

  const handleVideoInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      onVideoFileSelected(file);
      e.target.value = '';
    }
  };

  const handleOnnxInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      onOnnxFileSelected(file);
      e.target.value = '';
    }
  };

  const handleLoadedMetadata = () => {
    const video = videoRef.current;
    if (video && video.videoWidth > 0 && video.videoHeight > 0) {
      setVideoDims({ w: video.videoWidth, h: video.videoHeight });
    }
    onVideoMetadataLoaded();
  };

  const progressPct =
    durationSec > 0 ? Math.min(100, Math.max(0, (currentTimeSec / durationSec) * 100)) : 0;

  return (
    <section id="video-detector" className="space-y-4">
      <input
        ref={videoInputRef}
        type="file"
        accept=".mp4,.avi,.mov,.mkv,.webm,video/*"
        onChange={handleVideoInputChange}
        className="hidden"
      />
      <input
        ref={onnxInputRef}
        type="file"
        accept=".onnx"
        onChange={handleOnnxInputChange}
        className="hidden"
      />

      {/* Transient loading or error fallback if ONNX model is not ready */}
      {(modelStatus.state === 'loading' || modelStatus.state === 'error') && (
        <div className="mx-auto max-w-3xl flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-[#111827] px-4 py-3 text-xs">
          <div className="flex flex-wrap items-center gap-2.5 min-w-0">
            {modelStatus.state === 'loading' && (
              <>
                <div className="h-3.5 w-3.5 animate-spin rounded-full border-2 border-slate-600 border-t-sky-400 shrink-0" />
                <span className="font-medium text-slate-200">{modelStatus.progressText}</span>
                <span className="font-mono tabular-nums text-slate-400">({modelStatus.percent}%)</span>
              </>
            )}

            {modelStatus.state === 'error' && (
              <>
                <AlertTriangle className="h-4 w-4 text-red-400 shrink-0" />
                <span className="font-medium text-red-300">{modelStatus.message}</span>
                <button
                  type="button"
                  onClick={onRetryModelLoad}
                  className="underline text-slate-200 hover:text-white whitespace-nowrap shrink-0 cursor-pointer"
                >
                  Retry
                </button>
              </>
            )}
          </div>

          {modelStatus.state === 'error' && (
            <button
              type="button"
              onClick={() => onnxInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800/80 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <FileUp className="h-3.5 w-3.5 text-sky-400" />
              Upload Local .onnx Model
            </button>
          )}
        </div>
      )}

      {/* Main Upload / Compact Video Stage */}
      {!videoUrl && !isTranscoding ? (
        <div
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          className={`relative flex flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-28 sm:py-32 text-center transition-colors ${
            isDragging
              ? 'border-red-500 bg-red-500/5'
              : 'border-slate-700/80 bg-[#111827] hover:border-slate-600'
          }`}
        >
          <div className="mb-6 flex h-20 w-20 items-center justify-center rounded-2xl border border-slate-700 bg-[#182235] text-slate-200">
            <Upload className="h-9 w-9" />
          </div>

          <h2 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-100 max-w-xl">
            Upload Traffic Video for Accident Detection
          </h2>

          {transcodeError && (
            <div className="mt-5 flex items-center gap-2 rounded-lg border border-red-500/30 bg-red-500/10 px-4 py-2 text-xs text-red-300">
              <AlertTriangle className="h-4 w-4 shrink-0" />
              <span>{transcodeError}</span>
            </div>
          )}

          <div className="mt-8 flex flex-wrap items-center justify-center gap-3">
            <button
              type="button"
              onClick={() => videoInputRef.current?.click()}
              className="inline-flex items-center gap-2.5 rounded-xl bg-red-600 px-7 py-3.5 text-base font-semibold text-white hover:bg-red-500 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-red-500 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <FileVideo className="h-5 w-5" />
              Select Video File
            </button>
          </div>
        </div>
      ) : isTranscoding ? (
        <div className="mx-auto max-w-3xl flex flex-col items-center justify-center rounded-xl border border-slate-800 bg-[#111827] px-6 py-20 text-center">
          <div className="h-8 w-8 animate-spin rounded-full border-2 border-slate-700 border-t-red-500" />
          <h3 className="mt-4 text-base font-semibold text-slate-100">
            Preparing Video ({videoName})
          </h3>
          <p className="mt-1 text-sm text-slate-400">
            Converting video codec for browser playback compatibility...
          </p>
        </div>
      ) : (
        <div className="mx-auto max-w-3xl overflow-hidden rounded-xl border border-slate-800 bg-[#111827] shadow-lg">
          {activeAlert && (
            <div
              role="alert"
              className="flex flex-wrap items-center justify-between gap-3 border-b border-red-500/40 bg-red-600/20 px-4 py-2.5 text-xs text-red-100"
            >
              <div className="flex items-center gap-2.5 min-w-0">
                <AlertTriangle className="h-4 w-4 text-red-400 shrink-0" />
                <span className="font-semibold text-white">EMERGENCY ALERT: ACCIDENT</span>
              </div>
              <button
                type="button"
                onClick={onDismissAlert}
                aria-label="Dismiss alert banner"
                className="rounded-md p-1 text-red-200 hover:bg-red-500/20 hover:text-white transition-colors cursor-pointer"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
          )}

          {/* Compact Video + Confirmed-Only Bounding Box Canvas */}
          <div className="relative flex w-full items-center justify-center bg-black">
            <div
              className="relative w-full max-h-[380px]"
              style={{ aspectRatio: `${videoDims.w} / ${videoDims.h}` }}
            >
              <video
                ref={videoRef}
                src={videoUrl || undefined}
                playsInline
                muted
                onLoadedMetadata={handleLoadedMetadata}
                onError={onVideoError}
                onEnded={onVideoEnded}
                className="h-full w-full block object-contain"
              />
              <canvas
                ref={canvasRef}
                className="pointer-events-none absolute inset-0 h-full w-full"
              />
            </div>
          </div>

          {/* YouTube-style Red Progress Play Bar */}
          <div className="border-t border-slate-800 bg-[#0E1420] px-4 pt-3 pb-2">
            <div className="group relative flex h-4 items-center">
              <div className="relative h-1.5 w-full overflow-hidden rounded-full bg-slate-700 transition-all group-hover:h-2">
                <div
                  className="h-full rounded-full bg-red-600 transition-[width] duration-75"
                  style={{ width: `${progressPct}%` }}
                />
              </div>

              <div
                className="pointer-events-none absolute top-1/2 h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-red-500 shadow ring-2 ring-white/80 opacity-0 transition-opacity group-hover:opacity-100"
                style={{ left: `${progressPct}%` }}
              />

              <input
                type="range"
                min={0}
                max={durationSec > 0 ? durationSec : 1}
                step={0.05}
                value={currentTimeSec}
                onChange={(e) => onSeek(Number(e.target.value))}
                aria-label="Video timeline position"
                className="absolute inset-0 h-full w-full cursor-pointer opacity-0"
              />
            </div>
          </div>

          {/* Only Play on the left and Close on the right */}
          <div className="flex items-center justify-between gap-3 border-t border-slate-800/80 px-4 py-3">
            <button
              type="button"
              onClick={onTogglePlay}
              disabled={modelStatus.state !== 'ready'}
              className="inline-flex items-center gap-2 rounded-lg bg-red-600 px-4 py-2 text-xs font-medium text-white hover:bg-red-500 disabled:opacity-50 disabled:cursor-not-allowed transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
              {isPlaying ? 'Pause' : 'Play'}
            </button>

            <button
              type="button"
              onClick={onClearVideo}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800/70 px-4 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <X className="h-3.5 w-3.5" />
              Close
            </button>
          </div>
        </div>
      )}
    </section>
  );
}
