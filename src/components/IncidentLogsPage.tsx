import React, { useEffect, useMemo, useState } from 'react';
import { ArrowLeft, Calendar, Clock, Film, MapPin, Trash2 } from 'lucide-react';
import type { IncidentLogEntry } from '../types/accident';

interface VideoIncidentGroup {
  videoName: string;
  items: IncidentLogEntry[];
  latestAt: string;
  location: string;
}

interface IncidentLogsPageProps {
  incidents: IncidentLogEntry[];
  onBackToDetector: () => void;
  onDeleteIncident: (id: string) => void;
  onDeleteVideoGroup: (videoName: string) => void;
  onClearAll: () => void;
}

export function IncidentLogsPage({
  incidents,
  onBackToDetector,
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
        location: latest.location,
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

  useEffect(() => {
    if (videoGroups.length === 0) {
      setSelectedVideoName(null);
      return;
    }
    if (!selectedVideoName || !videoGroups.some((g) => g.videoName === selectedVideoName)) {
      setSelectedVideoName(videoGroups[0].videoName);
    }
  }, [videoGroups, selectedVideoName]);

  const selectedGroup = useMemo(
    () => videoGroups.find((g) => g.videoName === selectedVideoName) ?? videoGroups[0] ?? null,
    [videoGroups, selectedVideoName]
  );

  return (
    <section aria-label="Incident Log Page by Video" className="space-y-6 pb-12">
      {/* Page Top Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div className="flex flex-wrap items-center gap-4">
          <button
            type="button"
            onClick={onBackToDetector}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-800/80 px-3.5 py-2 text-xs font-medium text-slate-200 hover:bg-slate-700 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            Back to Video Detector
          </button>

          <div>
            <h1 className="text-xl font-semibold tracking-tight text-white">
              Accident Incident Logs
            </h1>
            <p className="text-xs text-slate-400 tabular-nums">
              {videoGroups.length} video events · {incidents.length} total logs recorded
            </p>
          </div>
        </div>

        {incidents.length > 0 && (
          <button
            type="button"
            onClick={onClearAll}
            className="inline-flex items-center gap-1.5 rounded-lg border border-red-500/30 bg-red-500/10 px-3.5 py-2 text-xs font-medium text-red-300 hover:bg-red-500/20 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Trash2 className="h-3.5 w-3.5" />
            Clear All Logs
          </button>
        )}
      </div>

      {videoGroups.length === 0 || !selectedGroup ? (
        <div className="rounded-xl border border-slate-800 bg-[#111827] px-6 py-20 text-center">
          <p className="text-base font-medium text-slate-200">No accident logs recorded yet</p>
          <p className="mx-auto mt-2 max-w-md text-xs text-slate-400">
            Upload and run detection on a traffic video. Confirmed accident events will be
            automatically logged here by video.
          </p>
          <button
            type="button"
            onClick={onBackToDetector}
            className="mt-6 inline-flex items-center gap-2 rounded-lg bg-red-600 px-4 py-2 text-xs font-medium text-white hover:bg-red-500 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            Go to Video Detector
          </button>
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-[320px_1fr] items-start">
          {/* Left Column: Select Event (By Video) */}
          <aside className="rounded-xl border border-slate-800 bg-[#111827] overflow-hidden">
            <div className="border-b border-slate-800 bg-[#0D131F] px-4 py-3">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                Select Event (By Video)
              </h2>
              <p className="mt-0.5 text-[11px] text-slate-500">
                Choose a video to view its incident log details
              </p>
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
                          {group.videoName}
                        </span>
                        <span
                          className={`font-mono text-[11px] tabular-nums shrink-0 ${
                            isSelected ? 'text-red-300 font-semibold' : 'text-slate-400'
                          }`}
                        >
                          {group.items.length} logs
                        </span>
                      </div>
                      <div className="truncate text-[11px] text-slate-400">{group.location}</div>
                      <div className="font-mono text-[10px] tabular-nums text-slate-500">
                        {group.latestAt}
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>
          </aside>

          {/* Right Column: Incident Log Details (Video Name, Timestamp, Frame, Location) */}
          <div className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-[#111827] px-5 py-4">
              <div className="min-w-0 space-y-1">
                <div className="flex items-center gap-2 min-w-0">
                  <Film className="h-4 w-4 text-red-400 shrink-0" />
                  <h2 className="truncate text-base font-semibold text-slate-100">
                    {selectedGroup.videoName}
                  </h2>
                </div>
                <div className="flex flex-wrap items-center gap-2 text-xs text-slate-400 tabular-nums">
                  <span>{selectedGroup.items.length} incidents recorded</span>
                  <span aria-hidden="true">·</span>
                  <span>{selectedGroup.location}</span>
                </div>
              </div>

              <button
                type="button"
                onClick={() => onDeleteVideoGroup(selectedGroup.videoName)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800/80 px-3 py-1.5 text-xs font-medium text-red-400 hover:bg-slate-700 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Trash2 className="h-3.5 w-3.5" />
                Delete This Video Log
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
                          Location
                        </div>
                        <div className="flex items-center gap-1.5 text-xs text-slate-200 min-w-0">
                          <MapPin className="h-3.5 w-3.5 text-slate-400 shrink-0" />
                          <span className="truncate">{inc.location}</span>
                        </div>
                      </div>
                    </div>

                    <button
                      type="button"
                      onClick={() => onDeleteIncident(inc.id)}
                      aria-label="Delete this log"
                      className="rounded-lg p-2 text-slate-500 hover:bg-slate-800 hover:text-red-400 transition-colors shrink-0 cursor-pointer"
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
