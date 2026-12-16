import React, { useEffect, useMemo, useState } from 'react';
import { Calendar, Clock, Eye, Film, ShieldAlert, Trash2, X } from 'lucide-react';
import type { IncidentLogEntry } from '../types/accident';

interface VideoIncidentGroup {
  videoName: string;
  items: IncidentLogEntry[];
  latestAt: string;
}

function stripVideoExtension(name: string): string {
  return name.replace(/\.(mp4|avi|mov|webm|mkv|m4v)$/i, '');
}

type PendingDeleteAction =
  | { type: 'clear_all' }
  | { type: 'delete_camera'; videoName: string }
  | { type: 'delete_log'; id: string };

interface IncidentLogsPageProps {
  incidents: IncidentLogEntry[];
  onDeleteIncident: (id: string) => void;
  onDeleteVideoGroup: (videoName: string) => void;
  onClearAll: () => void;
}

export function IncidentLogsPage({
  incidents,
  onDeleteIncident,
  onDeleteVideoGroup,
  onClearAll,
}: IncidentLogsPageProps) {
  const videoGroups = useMemo<VideoIncidentGroup[]>(() => {
    const map = new Map<string, IncidentLogEntry[]>();
    for (const item of incidents) {
      const key = item.videoName || 'unknown_video.mp4';
      const list = map.get(key);
      if (list) {
        list.push(item);
      } else {
        map.set(key, [item]);
      }
    }

    const groups: VideoIncidentGroup[] = [];
    for (const [videoName, items] of map.entries()) {
      const sorted = [...items].sort(
        (a, b) => new Date(b.detectedAtIso).getTime() - new Date(a.detectedAtIso).getTime()
      );
      const latest = sorted[0];
      groups.push({
        videoName,
        items: sorted,
        latestAt: latest.detectedAtFormatted,
      });
    }

    return groups.sort(
      (a, b) =>
        new Date(b.items[0].detectedAtIso).getTime() -
        new Date(a.items[0].detectedAtIso).getTime()
    );
  }, [incidents]);

  const [selectedVideoName, setSelectedVideoName] = useState<string | null>(
    videoGroups[0]?.videoName ?? null
  );
  const [previewIncident, setPreviewIncident] = useState<IncidentLogEntry | null>(null);
  const [pendingConfirm, setPendingConfirm] = useState<PendingDeleteAction | null>(null);

  useEffect(() => {
    if (videoGroups.length === 0) {
      setSelectedVideoName(null);
      return;
    }
    if (!selectedVideoName || !videoGroups.some((g) => g.videoName === selectedVideoName)) {
      setSelectedVideoName(videoGroups[0].videoName);
    }
  }, [videoGroups, selectedVideoName]);

  useEffect(() => {
    if (!previewIncident && !pendingConfirm) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setPreviewIncident(null);
        setPendingConfirm(null);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [previewIncident, pendingConfirm]);

  const selectedGroup = useMemo(
    () => videoGroups.find((g) => g.videoName === selectedVideoName) ?? videoGroups[0] ?? null,
    [videoGroups, selectedVideoName]
  );

  const confirmMessage = useMemo(() => {
    if (!pendingConfirm) return '';
    if (pendingConfirm.type === 'clear_all') {
      return 'Are you sure you want to clear all logs?';
    }
    if (pendingConfirm.type === 'delete_camera') {
      return 'Are you sure you want to delete this camera log?';
    }
    return 'Are you sure you want to delete this log?';
  }, [pendingConfirm]);

  const handleConfirmDelete = () => {
    if (!pendingConfirm) return;
    if (pendingConfirm.type === 'clear_all') {
      onClearAll();
    } else if (pendingConfirm.type === 'delete_camera') {
      onDeleteVideoGroup(pendingConfirm.videoName);
    } else {
      onDeleteIncident(pendingConfirm.id);
    }
    setPendingConfirm(null);
  };

  return (
    <section aria-label="Incident Log Page by Camera" className="space-y-6 pb-12">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <h1 className="text-xl font-bold tracking-tight text-white">Incident Log</h1>

        {incidents.length > 0 && (
          <button
            type="button"
            onClick={() => setPendingConfirm({ type: 'clear_all' })}
            className="inline-flex items-center rounded-lg border border-red-500/30 bg-red-500/10 px-4 py-2 text-xs font-medium text-red-300 hover:bg-red-500/20 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Clear All Logs
          </button>
        )}
      </div>

      {videoGroups.length === 0 || !selectedGroup ? (
        <div className="rounded-xl border border-slate-800 bg-[#111827] px-6 py-20 text-center">
          <p className="text-base font-medium text-slate-200">No accident logs recorded yet</p>
          <p className="mx-auto mt-2 max-w-md text-xs text-slate-400">
            Upload and run detection on a traffic video. Confirmed accident events will be
            automatically logged here.
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-[320px_1fr] items-start">
          {/* Left Column: Select Camera */}
          <aside className="rounded-xl border border-slate-800 bg-[#111827] overflow-hidden">
            <div className="border-b border-slate-800 bg-[#0D131F] px-4 py-3">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                Select Camera
              </h2>
            </div>

            <div className="divide-y divide-slate-800/80 max-h-[70vh] overflow-y-auto">
              {videoGroups.map((group) => {
                const isSelected = group.videoName === selectedGroup.videoName;
                return (
                  <button
                    key={group.videoName}
                    type="button"
                    onClick={() => setSelectedVideoName(group.videoName)}
                    className={`flex w-full items-start gap-3 p-3.5 text-left transition-colors cursor-pointer ${
                      isSelected
                        ? 'bg-red-500/10 text-white'
                        : 'hover:bg-slate-900/60 text-slate-300'
                    }`}
                  >
                    <Film
                      className={`mt-0.5 h-4 w-4 shrink-0 ${
                        isSelected ? 'text-red-400' : 'text-slate-500'
                      }`}
                    />

                    <div className="min-w-0 flex-1 space-y-1">
                      <div className="flex items-center justify-between gap-2">
                        <span className="truncate text-xs font-semibold text-slate-100">
                          {stripVideoExtension(group.videoName)}
                        </span>
                        <span
                          className={`font-mono text-[11px] tabular-nums shrink-0 ${
                            isSelected ? 'text-red-300 font-semibold' : 'text-slate-400'
                          }`}
                        >
                          {group.items.length} logs
                        </span>
                      </div>
                      <div className="font-mono text-[10px] tabular-nums text-slate-500">
                        {group.latestAt}
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>
          </aside>

          {/* Right Column: Camera Log Details */}
          <div className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-[#111827] px-5 py-4">
              <div className="flex items-center gap-2 min-w-0">
                <Film className="h-4 w-4 text-red-400 shrink-0" />
                <h2 className="truncate text-base font-semibold text-slate-100">
                  {stripVideoExtension(selectedGroup.videoName)}
                </h2>
              </div>

              <button
                type="button"
                onClick={() =>
                  setPendingConfirm({ type: 'delete_camera', videoName: selectedGroup.videoName })
                }
                className="inline-flex items-center rounded-lg border border-slate-700 bg-slate-800/80 px-3.5 py-1.5 text-xs font-medium text-red-400 hover:bg-slate-700 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                Delete Camera Logs
              </button>
            </div>

            <div className="overflow-hidden rounded-xl border border-slate-800 bg-[#111827]">
              <div className="divide-y divide-slate-800/80">
                {selectedGroup.items.map((inc) => (
                  <div
                    key={inc.id}
                    className="flex flex-wrap items-center justify-between gap-4 px-5 py-4 hover:bg-slate-900/40 transition-colors"
                  >
                    <div className="grid grid-cols-1 gap-3 sm:grid-cols-3 flex-1 min-w-0">
                      <div className="min-w-0 space-y-1">
                        <div className="text-[11px] uppercase tracking-wider text-slate-500">
                          Timestamp
                        </div>
                        <div className="flex items-center gap-1.5 font-mono text-xs text-slate-200 tabular-nums">
                          <Clock className="h-3.5 w-3.5 text-slate-400 shrink-0" />
                          <span>{inc.videoTimestampFormatted}</span>
                        </div>
                      </div>

                      <div className="min-w-0 space-y-1">
                        <div className="text-[11px] uppercase tracking-wider text-slate-500">
                          Date
                        </div>
                        <div className="flex items-center gap-1.5 text-xs text-slate-200 tabular-nums min-w-0">
                          <Calendar className="h-3.5 w-3.5 text-slate-400 shrink-0" />
                          <span className="truncate">{inc.detectedAtFormatted}</span>
                        </div>
                      </div>

                      <div className="min-w-0 space-y-1">
                        <div className="text-[11px] uppercase tracking-wider text-slate-500">
                          Accident
                        </div>
                        <div className="flex items-center gap-1.5 font-mono text-xs font-semibold text-red-400 tabular-nums">
                          <ShieldAlert className="h-3.5 w-3.5 text-red-400 shrink-0" />
                          <span>{(inc.confidence * 100).toFixed(1)}%</span>
                        </div>
                      </div>
                    </div>

                    <div className="flex items-center gap-1.5 shrink-0">
                      <button
                        type="button"
                        onClick={() => setPreviewIncident(inc)}
                        aria-label="View incident snapshot"
                        title="View Snapshot"
                        className="rounded-lg p-2 text-slate-400 hover:bg-slate-800 hover:text-sky-400 transition-colors cursor-pointer"
                      >
                        <Eye className="h-4 w-4" />
                      </button>

                      <button
                        type="button"
                        onClick={() => setPendingConfirm({ type: 'delete_log', id: inc.id })}
                        aria-label="Delete this log"
                        title="Delete Log"
                        className="rounded-lg p-2 text-slate-500 hover:bg-slate-800 hover:text-red-400 transition-colors cursor-pointer"
                      >
                        <Trash2 className="h-4 w-4" />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Confirmation Modal (No = Red, Yes = Neutral) */}
      {pendingConfirm && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Confirm Deletion"
          onClick={() => setPendingConfirm(null)}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-xs"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-sm rounded-xl border border-slate-700 bg-[#111827] p-6 shadow-2xl"
          >
            <h3 className="text-sm font-semibold text-white">Confirm Action</h3>
            <p className="mt-2 text-xs text-slate-300 leading-relaxed">{confirmMessage}</p>

            <div className="mt-5 flex items-center justify-end gap-2.5">
              <button
                type="button"
                onClick={handleConfirmDelete}
                className="rounded-lg border border-slate-600 bg-slate-800 px-4 py-2 text-xs font-medium text-slate-200 hover:bg-slate-700 transition-colors cursor-pointer"
              >
                Yes
              </button>
              <button
                type="button"
                onClick={() => setPendingConfirm(null)}
                className="rounded-lg bg-red-600 px-4 py-2 text-xs font-medium text-white hover:bg-red-500 transition-colors cursor-pointer"
              >
                No
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Incident Snapshot Preview Modal */}
      {previewIncident && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Incident Snapshot Preview"
          onClick={() => setPreviewIncident(null)}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-xs"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-3xl overflow-hidden rounded-xl border border-slate-700 bg-[#111827] shadow-2xl"
          >
            <div className="flex items-center justify-between gap-4 border-b border-slate-800 px-5 py-3.5">
              <div className="flex flex-wrap items-center gap-3 text-xs">
                <span className="font-mono font-semibold text-red-400 tabular-nums">
                  Accident {(previewIncident.confidence * 100).toFixed(1)}%
                </span>
                <span className="text-slate-600">·</span>
                <span className="font-mono text-slate-300 tabular-nums">
                  {previewIncident.videoTimestampFormatted}
                </span>
                <span className="text-slate-600">·</span>
                <span className="text-slate-400 tabular-nums">
                  {previewIncident.detectedAtFormatted}
                </span>
              </div>

              <button
                type="button"
                onClick={() => setPreviewIncident(null)}
                aria-label="Close snapshot preview"
                className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white transition-colors cursor-pointer"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="flex items-center justify-center bg-black p-4">
              {previewIncident.snapshotDataUrl ? (
                <img
                  src={previewIncident.snapshotDataUrl}
                  alt={`Accident snapshot at ${previewIncident.videoTimestampFormatted}`}
                  className="max-h-[70vh] w-auto rounded-lg object-contain"
                />
              ) : (
                <div className="py-16 text-center text-xs text-slate-400">
                  No snapshot image available for this log entry.
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
