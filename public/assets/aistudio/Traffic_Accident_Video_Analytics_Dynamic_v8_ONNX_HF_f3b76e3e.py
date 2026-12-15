import os
import io
import csv
import json
import glob
import math
import uuid
import sqlite3
import tempfile
from collections import deque
from pathlib import Path
from datetime import datetime, timezone
from dataclasses import dataclass, field
from typing import Union, Optional, List, Dict, Any, Tuple

import cv2
import torch
import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
from ultralytics import YOLO

DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'
HF_ONNX_MODEL_URL = 'https://huggingface.co/spaces/algojo7/deep-learning-model/resolve/main/best_fixed.onnx'


def download_hf_onnx(url: str = HF_ONNX_MODEL_URL, dest_path: str = 'models/best_fixed.onnx') -> str:
    """Mengunduh best_fixed.onnx dari Hugging Face Static Space jika belum ada di cache lokal."""
    target = Path(dest_path)
    if target.is_file() and target.stat().st_size > 1024:
        return str(target.resolve())
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f'[Download] Mengunduh model ONNX dari Hugging Face: {url}')
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with open(target, 'wb') as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    print(f'[OK] Model ONNX tersimpan ({target.stat().st_size / (1024 * 1024):.2f} MB): {target.resolve()}')
    return str(target.resolve())


def find_best_weights(custom_path: Optional[str] = None) -> str:
    """Mencari model ONNX/PT lokal atau otomatis unduh best_fixed.onnx dari Hugging Face."""
    if custom_path and Path(custom_path).is_file():
        return str(Path(custom_path).resolve())

    search_patterns = [
        'best_fixed.onnx',
        'models/best_fixed.onnx',
        'best_limbad_v8.onnx',
        'models/best_limbad_v8.onnx',
        'best.onnx',
        'best_fixed.pt',
        'best.pt',
        '**/best_fixed.onnx',
        '**/best.onnx',
        '**/best.pt',
    ]
    for pattern in search_patterns:
        matches = sorted(glob.glob(pattern, recursive=True))
        for m in matches:
            if Path(m).is_file() and Path(m).stat().st_size > 1024:
                return str(Path(m).resolve())

    return download_hf_onnx(HF_ONNX_MODEL_URL, 'models/best_fixed.onnx')


@dataclass
class SystemConfig:
    # Model & Inference (Auto-download best_fixed.onnx dari Hugging Face)
    model_weights: Optional[Union[str, Path, bytes, io.BytesIO]] = HF_ONNX_MODEL_URL
    strict_custom_weights: bool = True
    fallback_weights: str = 'yolov8n.pt'
    iou_threshold: float = 0.45
    imgsz: Optional[int] = 640
    device: str = DEVICE
    target_classes: Optional[List[str]] = None

    # 1) Adaptive Night Vision (LAB-CLAHE + Dynamic Confidence Threshold)
    enable_night_clahe: bool = True
    night_luma_threshold: float = 95.0
    clahe_clip_limit: float = 2.6
    conf_trigger_day: float = 0.46
    conf_trigger_night: float = 0.30
    conf_track: float = 0.16               # Ambang pelacakan rendah agar tetap mengunci bangkai mobil berasap
    consecutive_frames_required: int = 3
    persistence_iou_min: float = 0.20
    max_missed_frames: int = 12            # Grace period untuk kandidat yang BELUM terkonfirmasi
    post_crash_hold_seconds: float = 10.0  # Kunci bounding box minimal 10 detik pasca-tabrakan meski tertutup asap
    post_crash_reattach_iou: float = 0.20  # Sambungkan ulang deteksi baru di lokasi TKP yang sama ke insiden aktif
    bbox_smoothing_alpha: float = 0.55

    # 2) Anti-Stationary Gate (Blokir 100% Mobil Parkir & Antre Lampu Merah)
    enable_motion_gate: bool = True
    motion_history_seconds: float = 2.5
    min_net_displacement_diag: float = 0.045   # Minimal perpindahan bersih 4.5% diagonal frame (anti-jitter)
    min_pre_impact_speed_diag: float = 0.065   # Minimal kecepatan puncak 6.5% diagonal frame/detik
    min_roi_pixel_motion: float = 3.2          # Minimal aktivitas piksel area inti kendaraan

    # 3) Crash Kinematics Gate (Bedakan Kecelakaan Nyata vs Motor/Mobil Belok Normal)
    enable_crash_kinematics_gate: bool = True
    min_impact_speed_drop_ratio: float = 0.52  # Kecepatan pasca-benturan turun >= 52% dari kecepatan puncak
    min_spinout_angle_deg: float = 55.0        # Atau perubahan arah mendadak >= 55 derajat + speed drop >= 30%
    min_aspect_ratio_collapse: float = 1.45    # Atau motor/pengendara rebah mendatar (rasio W/H melonjak >= 1.45x)
    min_vehicle_overlap_iou: float = 0.15      # Atau dua track kendaraan terpisah bertabrakan/overlap

    # 4) Incident Logging & Telegram Alert
    output_dir: str = 'limbad_v8_incidents'
    location_name: str = 'CCTV Traffic Node 01'
    cooldown_seconds: float = 15.0
    telegram_bot_token: str = ''
    telegram_chat_id: str = ''


class IncidentLogger:
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.snapshots_dir = self.output_dir / 'snapshots'
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)

        self.csv_path = self.output_dir / 'incidents.csv'
        self.json_path = self.output_dir / 'incidents.json'
        self.db_path = self.output_dir / 'incidents.db'

        self._init_csv()
        self._init_json()
        self._init_sqlite()

    def _init_csv(self):
        if not self.csv_path.exists():
            with open(self.csv_path, mode='w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'incident_id', 'timestamp_utc', 'video_source', 'frame_index',
                    'video_timestamp_sec', 'class_name', 'confidence', 'crash_reason',
                    'bbox_xyxy', 'location', 'snapshot_path', 'telegram_sent'
                ])

    def _init_json(self):
        if not self.json_path.exists():
            with open(self.json_path, mode='w', encoding='utf-8') as f:
                json.dump([], f, indent=2)

    def _init_sqlite(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS incidents (
                    incident_id TEXT PRIMARY KEY,
                    timestamp_utc TEXT NOT NULL,
                    video_source TEXT NOT NULL,
                    frame_index INTEGER NOT NULL,
                    video_timestamp_sec REAL NOT NULL,
                    class_name TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    crash_reason TEXT NOT NULL,
                    bbox_xyxy TEXT NOT NULL,
                    location TEXT NOT NULL,
                    snapshot_path TEXT NOT NULL,
                    telegram_sent INTEGER NOT NULL
                )
            """)
            conn.commit()

    def log_incident(self, record: Dict[str, Any]):
        with open(self.csv_path, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                record['incident_id'], record['timestamp_utc'], record['video_source'],
                record['frame_index'], record['video_timestamp_sec'], record['class_name'],
                record['confidence'], record['crash_reason'], json.dumps(record['bbox_xyxy']),
                record['location'], record['snapshot_path'], int(record['telegram_sent'])
            ])

        try:
            with open(self.json_path, mode='r', encoding='utf-8') as f:
                existing = json.load(f)
        except Exception:
            existing = []
        existing.append(record)
        with open(self.json_path, mode='w', encoding='utf-8') as f:
            json.dump(existing, f, indent=2)

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO incidents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                record['incident_id'], record['timestamp_utc'], record['video_source'],
                record['frame_index'], record['video_timestamp_sec'], record['class_name'],
                record['confidence'], record['crash_reason'], json.dumps(record['bbox_xyxy']),
                record['location'], record['snapshot_path'], int(record['telegram_sent'])
            ))
            conn.commit()


class TelegramAlertDispatcher:
    def __init__(self, bot_token: str, chat_id: str):
        self.bot_token = bot_token.strip()
        self.chat_id = chat_id.strip()
        self.enabled = bool(self.bot_token and self.chat_id)

    def send_alert(self, record: Dict[str, Any]) -> bool:
        if not self.enabled:
            return False
        caption = (
            f"🚨 *EMERGENCY TRAFFIC ACCIDENT ALERT* 🚨\n\n"
            f"• *ID Insiden:* `{record['incident_id']}`\n"
            f"• *Lokasi:* {record['location']}\n"
            f"• *Severity:* {record['class_name']} ({record['confidence'] * 100:.1f}%)\n"
            f"• *Trigger Fisik:* `{record['crash_reason']}`\n"
            f"• *Waktu Video:* Detik ke-{record['video_timestamp_sec']:.2f}"
        )
        url = f'https://api.telegram.org/bot{self.bot_token}/sendPhoto'
        try:
            with open(record['snapshot_path'], 'rb') as photo_file:
                resp = requests.post(
                    url,
                    data={'chat_id': self.chat_id, 'caption': caption, 'parse_mode': 'Markdown'},
                    files={'photo': photo_file},
                    timeout=10
                )
            return resp.status_code == 200
        except Exception as e:
            print(f'[Telegram Warning] Gagal kirim alert: {e}')
            return False


class TrafficAccidentEngine:
    SEVERITY_COLORS = {
        'severe': (0, 0, 255),
        'fatal': (0, 0, 255),
        'major': (0, 0, 255),
        'moderate': (0, 140, 255),
        'mild': (0, 215, 255),
        'minor': (0, 215, 255),
        'accident': (0, 0, 255),
    }

    def __init__(
        self,
        config: SystemConfig,
        weights_source: Optional[Union[str, Path, bytes, io.BytesIO]] = None
    ):
        self.config = config
        self._temp_weights_path: Optional[str] = None
        raw_weights = weights_source if weights_source is not None else config.model_weights
        resolved_weights = self._resolve_weights_input(raw_weights)

        print(f'[LIMBAD v8.2] Memuat model ONNX: {resolved_weights}')
        self.model = YOLO(resolved_weights, task='detect')

        model_imgsz = getattr(self.model, 'overrides', {}).get('imgsz', 640)
        if isinstance(model_imgsz, (list, tuple)):
            model_imgsz = model_imgsz[0]
        self.inference_imgsz = config.imgsz or int(model_imgsz or 640)

        self.clahe = cv2.createCLAHE(clipLimit=config.clahe_clip_limit, tileGridSize=(8, 8))
        self.active_target_classes = self._determine_target_classes()
        print(f'[LIMBAD v8.2] Kelas model: {self.model.names} | Target aktif: {self.active_target_classes}')

        self.logger = IncidentLogger(config.output_dir)
        self.alerter = TelegramAlertDispatcher(config.telegram_bot_token, config.telegram_chat_id)

    def _resolve_weights_input(self, raw_weights: Any) -> str:
        if raw_weights is None:
            return find_best_weights()
        if isinstance(raw_weights, (bytes, io.BytesIO)):
            data = raw_weights.getvalue() if isinstance(raw_weights, io.BytesIO) else raw_weights
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.onnx')
            tmp.write(data)
            tmp.flush()
            tmp.close()
            self._temp_weights_path = tmp.name
            return tmp.name
        w_str = str(raw_weights).strip()
        if w_str.startswith('http://') or w_str.startswith('https://'):
            return download_hf_onnx(w_str, 'models/best_fixed.onnx')
        return find_best_weights(w_str)

    def _determine_target_classes(self) -> List[str]:
        if self.config.target_classes:
            return [c.lower() for c in self.config.target_classes]
        names = [str(v).lower() for v in self.model.names.values()]
        non_acc = {'normal', 'no_accident', 'non_accident', 'safe', 'background'}
        filtered = [n for n in names if n not in non_acc]
        return filtered if filtered else names

    def _preprocess_lighting(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, bool, float]:
        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        mean_luma = float(np.mean(l_chan))
        is_night = self.config.enable_night_clahe and (mean_luma < self.config.night_luma_threshold)
        if is_night:
            l_enh = self.clahe.apply(l_chan)
            return cv2.cvtColor(cv2.merge((l_enh, a_chan, b_chan)), cv2.COLOR_LAB2BGR), True, mean_luma
        return frame_bgr, False, mean_luma

    @staticmethod
    def _compute_iou(box_a: List[float], box_b: List[float]) -> float:
        x1 = max(box_a[0], box_b[0])
        y1 = max(box_a[1], box_b[1])
        x2 = min(box_a[2], box_b[2])
        y2 = min(box_a[3], box_b[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if inter <= 0.0:
            return 0.0
        area_a = max(1e-6, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
        area_b = max(1e-6, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
        return inter / (area_a + area_b - inter)

    @staticmethod
    def _box_center_dist_norm(box_a: List[float], box_b: List[float], diag_len: float) -> float:
        ax, ay = 0.5 * (box_a[0] + box_a[2]), 0.5 * (box_a[1] + box_a[3])
        bx, by = 0.5 * (box_b[0] + box_b[2]), 0.5 * (box_b[1] + box_b[3])
        return math.hypot(ax - bx, ay - by) / max(1.0, diag_len)

    def _compute_roi_peak_motion(self, gray_history: deque, bbox: List[float], fps: float) -> float:
        if len(gray_history) < 2:
            return 0.0
        h, w = gray_history[-1].shape[:2]
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        ix1 = max(0, int(x1 + 0.20 * bw))
        iy1 = max(0, int(y1 + 0.20 * bh))
        ix2 = min(w, int(x2 - 0.20 * bw))
        iy2 = min(h, int(y2 - 0.20 * bh))
        if (ix2 - ix1) < 6 or (iy2 - iy1) < 6:
            return 0.0

        curr_roi = gray_history[-1][iy1:iy2, ix1:ix2]
        step = max(1, int(round(fps * 0.1)))
        indices = [len(gray_history) - 2]
        if len(gray_history) - 1 - step >= 0:
            indices.append(len(gray_history) - 1 - step)

        scores = []
        for idx in indices:
            prev_roi = gray_history[idx][iy1:iy2, ix1:ix2]
            diff = cv2.absdiff(curr_roi, prev_roi)
            scores.append(float(np.mean(diff)))
        return max(scores) if scores else 0.0

    def _evaluate_track_physics(
        self,
        track: Dict[str, Any],
        all_tracks: List[Dict[str, Any]],
        diag_len: float,
        roi_motion: float,
        is_night: bool
    ) -> Tuple[bool, str]:
        """
        Gerbang 2-Tahap + Post-Crash Scene Lock:
        - Jika track SUDAH terkonfirmasi kecelakaan, kunci statusnya agar kotak TIDAK hilang
          saat mobil berhenti total atau tertutup kepulan asap/silau lampu di akhir video.
        - Jika belum terkonfirmasi, wajib lolos Tahap 1 (Anti-Stationary) & Tahap 2 (Crash Kinematics).
        """
        if track['is_confirmed']:
            return True, track.get('crash_reason', 'CONFIRMED_LOCKED')

        req_conf = self.config.conf_trigger_night if is_night else self.config.conf_trigger_day
        if track['conf'] < req_conf:
            return False, 'LOW_CONF'

        pts = list(track['traj_history'])  # [(t, cx, cy, w, h), ...]
        if len(pts) < 3:
            return False, 'WARMUP_TRACK'

        # --- TAHAP 1: ANTI-STATIONARY (Net Displacement & Kecepatan Nyata) ---
        if self.config.enable_motion_gate:
            t0, x0, y0, _, _ = pts[0]
            t1, x1, y1, _, _ = pts[-1]
            net_disp_diag = math.hypot(x1 - x0, y1 - y0) / max(1.0, diag_len)

            step_speeds = []
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    dt = pts[j][0] - pts[i][0]
                    if dt >= 0.20:
                        d_norm = math.hypot(pts[j][1] - pts[i][1], pts[j][2] - pts[i][2]) / max(1.0, diag_len)
                        step_speeds.append(d_norm / dt)
                        break

            peak_speed = max(step_speeds) if step_speeds else 0.0
            track['peak_speed'] = round(peak_speed, 4)
            track['net_disp'] = round(net_disp_diag, 4)

            if (
                net_disp_diag < self.config.min_net_displacement_diag
                or peak_speed < self.config.min_pre_impact_speed_diag
                or roi_motion < self.config.min_roi_pixel_motion
            ):
                return False, 'REJECTED_STATIONARY'

        # --- TAHAP 2: CRASH KINEMATICS (Tolak Motor/Mobil Belok Normal) ---
        if not self.config.enable_crash_kinematics_gate:
            return True, 'MOTION_VERIFIED'

        seg_speeds = []
        headings = []
        for i in range(1, len(pts)):
            dt = max(1e-3, pts[i][0] - pts[i - 1][0])
            dx = pts[i][1] - pts[i - 1][1]
            dy = pts[i][2] - pts[i - 1][2]
            spd = (math.hypot(dx, dy) / max(1.0, diag_len)) / dt
            seg_speeds.append(spd)
            if math.hypot(dx, dy) > 2.0:
                headings.append((pts[i][0], math.degrees(math.atan2(dy, dx))))

        pre_speed = float(np.percentile(seg_speeds[:-1], 85)) if len(seg_speeds) >= 3 else (seg_speeds[0] if seg_speeds else 0.0)
        post_speed = float(np.mean(seg_speeds[-2:])) if len(seg_speeds) >= 2 else (seg_speeds[-1] if seg_speeds else 0.0)
        speed_drop_ratio = (pre_speed - post_speed) / max(1e-5, pre_speed) if pre_speed > 0 else 0.0

        # Signature A: Impact Deceleration
        has_impact_decel = (
            pre_speed >= self.config.min_pre_impact_speed_diag
            and speed_drop_ratio >= self.config.min_impact_speed_drop_ratio
        )

        # Signature B: Abrupt Trajectory Kink / Spin-Out
        max_kink_deg = 0.0
        for i in range(1, len(headings)):
            if (headings[i][0] - headings[i - 1][0]) <= 0.50:
                diff_deg = abs((headings[i][1] - headings[i - 1][1] + 180.0) % 360.0 - 180.0)
                max_kink_deg = max(max_kink_deg, diff_deg)
        has_spinout = (max_kink_deg >= self.config.min_spinout_angle_deg) and (speed_drop_ratio >= 0.30)

        # Signature C: Fallen Rider / Aspect-Ratio Collapse
        ar_list = [p[3] / max(1.0, p[4]) for p in pts]
        initial_ar = float(np.median(ar_list[:max(1, len(ar_list) // 2)]))
        recent_ar = float(np.mean(ar_list[-2:]))
        ar_jump = recent_ar / max(1e-4, initial_ar)
        has_fallen_collapse = (ar_jump >= self.config.min_aspect_ratio_collapse) and (speed_drop_ratio >= 0.25)

        # Signature D: Multi-Vehicle Convergence / Overlap
        has_collision_overlap = False
        for other in all_tracks:
            if other['id'] == track['id']:
                continue
            iou_now = self._compute_iou(track['bbox'], other['bbox'])
            if iou_now >= self.config.min_vehicle_overlap_iou:
                has_collision_overlap = True
                break

        if has_impact_decel:
            return True, f'IMPACT_DECEL (drop={speed_drop_ratio*100:.0f}%)'
        if has_spinout:
            return True, f'SPINOUT_KINK ({max_kink_deg:.0f}deg)'
        if has_fallen_collapse:
            return True, f'FALLEN_COLLAPSE (ARx{ar_jump:.2f})'
        if has_collision_overlap:
            return True, 'VEHICLE_COLLISION_IOU'

        return False, 'REJECTED_SMOOTH_TURN_OR_CRUISE'

    def _resolve_video_input(
        self,
        video_source: Union[str, Path, bytes, io.BytesIO, int],
        source_name: Optional[str] = None
    ) -> Tuple[Union[str, int], str, Optional[str]]:
        if isinstance(video_source, int):
            return video_source, source_name or f'camera_{video_source}', None
        if isinstance(video_source, (bytes, io.BytesIO)):
            data = video_source.getvalue() if isinstance(video_source, io.BytesIO) else video_source
            suffix = Path(source_name).suffix if source_name else '.mp4'
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix or '.mp4')
            tmp.write(data)
            tmp.flush()
            tmp.close()
            return tmp.name, source_name or Path(tmp.name).name, tmp.name
        path_str = str(video_source)
        return path_str, source_name or Path(path_str).name, None

    def process_video(
        self,
        video_source: Union[str, Path, bytes, io.BytesIO, int],
        source_name: Optional[str] = None,
        save_annotated_video: bool = True,
        max_frames: Optional[int] = None
    ) -> Dict[str, Any]:
        capture_target, resolved_name, temp_file_path = self._resolve_video_input(video_source, source_name)
        cap = cv2.VideoCapture(capture_target)
        if not cap.isOpened():
            if temp_file_path and os.path.exists(temp_file_path):
                os.remove(temp_file_path)
            raise ValueError(f'Gagal membuka sumber video: {resolved_name}')

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        diag_len = math.hypot(width, height)
        history_maxlen = max(15, int(round(self.config.motion_history_seconds * fps)))
        post_crash_hold_frames = max(30, int(round(self.config.post_crash_hold_seconds * fps)))

        out_video_path = None
        writer = None
        if save_annotated_video:
            out_video_path = str(Path(self.config.output_dir) / f'annotated_{Path(resolved_name).stem}.mp4')
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(out_video_path, fourcc, fps, (width, height))

        active_tracks: List[Dict[str, Any]] = []
        confirmed_accident_zones: List[Dict[str, Any]] = []  # Memori TKP terkonfirmasi untuk re-attach
        next_track_id = 1
        gray_history: deque = deque(maxlen=history_maxlen)
        last_alert_video_sec = -self.config.cooldown_seconds
        frame_index = 0
        confirmed_accident_frames = 0
        logged_incidents: List[Dict[str, Any]] = []

        diag_stats: Dict[str, Any] = {
            'fps': round(fps, 2),
            'motion_history_frames': history_maxlen,
            'post_crash_hold_frames': post_crash_hold_frames,
            'peak_raw_confidence': 0.0,
            'peak_raw_class': None,
            'peak_raw_timestamp_sec': None,
            'peak_motion_score': 0.0,
            'rejected_static_candidates': 0,
            'rejected_turning_or_cruise_candidates': 0,
        }

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if max_frames is not None and frame_index >= max_frames:
                    break

                video_sec = frame_index / fps
                proc_frame, is_night, mean_luma = self._preprocess_lighting(frame)
                gray_blur = cv2.GaussianBlur(cv2.cvtColor(proc_frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
                gray_history.append(gray_blur)

                probe_conf = min(0.12, self.config.conf_track)
                results = self.model.predict(
                    source=proc_frame,
                    conf=probe_conf,
                    iou=self.config.iou_threshold,
                    imgsz=self.inference_imgsz,
                    verbose=False
                )

                raw_dets = []
                for r in results:
                    if r.boxes is None:
                        continue
                    for box in r.boxes:
                        cls_id = int(box.cls[0].item())
                        cls_name = str(self.model.names.get(cls_id, str(cls_id)))
                        conf = float(box.conf[0].item())
                        xyxy = [float(v) for v in box.xyxy[0].tolist()]
                        if cls_name.lower() in self.active_target_classes:
                            if conf > diag_stats['peak_raw_confidence']:
                                diag_stats['peak_raw_confidence'] = round(conf, 4)
                                diag_stats['peak_raw_class'] = cls_name
                                diag_stats['peak_raw_timestamp_sec'] = round(video_sec, 2)
                            if conf >= self.config.conf_track:
                                raw_dets.append({'xyxy': xyxy, 'cls_name': cls_name, 'conf': conf})

                # Asosiasi IoU (prioritaskan track yang sudah is_confirmed)
                matched_trk_indices = set()
                matched_det_indices = set()
                pairs = []
                for ti, trk in enumerate(active_tracks):
                    for di, det in enumerate(raw_dets):
                        iou = self._compute_iou(trk['bbox'], det['xyxy'])
                        min_req_iou = 0.10 if trk['is_confirmed'] else self.config.persistence_iou_min
                        if iou >= min_req_iou:
                            priority = (1 if trk['is_confirmed'] else 0, iou)
                            pairs.append((priority, ti, di))
                pairs.sort(key=lambda x: x[0], reverse=True)

                alpha = self.config.bbox_smoothing_alpha
                for _, ti, di in pairs:
                    if ti in matched_trk_indices or di in matched_det_indices:
                        continue
                    matched_trk_indices.add(ti)
                    matched_det_indices.add(di)
                    trk = active_tracks[ti]
                    det = raw_dets[di]
                    trk['bbox'] = [
                        alpha * det['xyxy'][k] + (1.0 - alpha) * trk['bbox'][k] for k in range(4)
                    ]
                    trk['cls_name'] = det['cls_name']
                    trk['conf'] = det['conf']
                    trk['peak_conf'] = max(trk['peak_conf'], det['conf'])
                    trk['missed'] = 0

                # Deteksi baru: cek apakah berada di zona kecelakaan yang sudah terkonfirmasi (Post-Crash Re-Attach)
                for di, det in enumerate(raw_dets):
                    if di not in matched_det_indices:
                        reattached_zone = None
                        for zone in confirmed_accident_zones:
                            if (video_sec - zone['last_seen_sec']) <= self.config.post_crash_hold_seconds:
                                iou_z = self._compute_iou(zone['bbox'], det['xyxy'])
                                dist_z = self._box_center_dist_norm(zone['bbox'], det['xyxy'], diag_len)
                                if iou_z >= self.config.post_crash_reattach_iou or dist_z <= 0.12:
                                    reattached_zone = zone
                                    break

                        active_tracks.append({
                            'id': reattached_zone['track_id'] if reattached_zone else next_track_id,
                            'bbox': det['xyxy'],
                            'cls_name': det['cls_name'],
                            'conf': det['conf'],
                            'peak_conf': det['conf'],
                            'streak': self.config.consecutive_frames_required if reattached_zone else 0,
                            'missed': 0,
                            'is_confirmed': bool(reattached_zone),
                            'status_tag': reattached_zone['crash_reason'] if reattached_zone else 'WARMUP_TRACK',
                            'crash_reason': reattached_zone['crash_reason'] if reattached_zone else '',
                            'peak_speed': 0.0,
                            'net_disp': 0.0,
                            'traj_history': deque(maxlen=history_maxlen),
                        })
                        if not reattached_zone:
                            next_track_id += 1

                # Update Riwayat & Evaluasi Physics Gate + Post-Crash Hold
                surviving_tracks = []
                for ti, trk in enumerate(active_tracks):
                    if ti not in matched_trk_indices:
                        trk['missed'] += 1
                        allowed_missed = (
                            post_crash_hold_frames
                            if trk['is_confirmed']
                            else self.config.max_missed_frames
                        )
                        if trk['missed'] > allowed_missed:
                            continue

                    x1, y1, x2, y2 = trk['bbox']
                    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
                    trk['traj_history'].append((video_sec, cx, cy, bw, bh))

                    roi_mot = self._compute_roi_peak_motion(gray_history, trk['bbox'], fps)
                    diag_stats['peak_motion_score'] = max(diag_stats['peak_motion_score'], round(roi_mot, 2))

                    passed, reason = self._evaluate_track_physics(
                        trk, active_tracks, diag_len, roi_mot, is_night
                    )
                    trk['status_tag'] = reason

                    if passed:
                        trk['streak'] += 1
                        if trk['streak'] >= self.config.consecutive_frames_required:
                            trk['is_confirmed'] = True
                            trk['crash_reason'] = reason
                            # Simpan/perbarui zona TKP terkonfirmasi
                            updated_zone = False
                            for zone in confirmed_accident_zones:
                                if zone['track_id'] == trk['id']:
                                    zone['bbox'] = trk['bbox']
                                    zone['last_seen_sec'] = video_sec
                                    updated_zone = True
                                    break
                            if not updated_zone:
                                confirmed_accident_zones.append({
                                    'track_id': trk['id'],
                                    'bbox': trk['bbox'],
                                    'crash_reason': reason,
                                    'last_seen_sec': video_sec,
                                })
                    else:
                        if not trk['is_confirmed']:
                            trk['streak'] = max(0, trk['streak'] - 1)
                        if reason == 'REJECTED_STATIONARY':
                            diag_stats['rejected_static_candidates'] += 1
                        elif reason == 'REJECTED_SMOOTH_TURN_OR_CRUISE':
                            diag_stats['rejected_turning_or_cruise_candidates'] += 1

                    surviving_tracks.append(trk)
                active_tracks = surviving_tracks

                # Visualisasi HUD
                annotated = proc_frame.copy()
                confirmed_now = [t for t in active_tracks if t['is_confirmed']]
                if confirmed_now:
                    confirmed_accident_frames += 1

                for trk in active_tracks:
                    x1, y1, x2, y2 = [int(round(v)) for v in trk['bbox']]
                    if trk['is_confirmed']:
                        color = self.SEVERITY_COLORS.get(trk['cls_name'].lower(), (0, 0, 255))
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
                        disp_conf = trk['conf'] if trk['missed'] == 0 else trk['peak_conf']
                        hold_suffix = ' [POST-CRASH LOCK]' if trk['missed'] > 0 else ''
                        label = f"ACCIDENT #{trk['id']} {trk['cls_name'].upper()} ({disp_conf*100:.0f}%) [{trk['crash_reason']}]{hold_suffix}"
                        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
                        cv2.rectangle(annotated, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
                        cv2.putText(annotated, label, (x1 + 3, max(14, y1 - 4)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2)
                    else:
                        diag_lbl = f"ID:{trk['id']} [{trk['status_tag']}] {trk['conf']:.2f}"
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), (160, 160, 160), 1)
                        cv2.putText(annotated, diag_lbl, (x1, max(14, y1 - 4)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)

                mode_str = f"NIGHT-CLAHE (Luma:{mean_luma:.0f})" if is_night else f"DAY (Luma:{mean_luma:.0f})"
                status_banner = (
                    f"LIMBAD v8.2 | {mode_str} | Confirmed:{len(confirmed_now)} | "
                    f"StaticRej:{diag_stats['rejected_static_candidates']} | "
                    f"Turn/CruiseRej:{diag_stats['rejected_turning_or_cruise_candidates']}"
                )
                cv2.rectangle(annotated, (0, 0), (width, 30), (18, 18, 18), -1)
                cv2.putText(annotated, status_banner, (10, 21),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 180), 2)

                if confirmed_now and (video_sec - last_alert_video_sec) >= self.config.cooldown_seconds:
                    best_trk = max(confirmed_now, key=lambda t: t['peak_conf'])
                    inc_id = f"INC_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:5].upper()}"
                    snap_path = str(self.logger.snapshots_dir / f'{inc_id}.jpg')
                    cv2.imwrite(snap_path, annotated)

                    record = {
                        'incident_id': inc_id,
                        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
                        'video_source': resolved_name,
                        'frame_index': frame_index,
                        'video_timestamp_sec': round(video_sec, 2),
                        'class_name': best_trk['cls_name'],
                        'confidence': round(best_trk['peak_conf'], 4),
                        'crash_reason': best_trk['crash_reason'],
                        'bbox_xyxy': [round(v, 2) for v in best_trk['bbox']],
                        'location': self.config.location_name,
                        'snapshot_path': snap_path,
                        'telegram_sent': False,
                    }
                    record['telegram_sent'] = self.alerter.send_alert(record)
                    self.logger.log_incident(record)
                    logged_incidents.append(record)
                    last_alert_video_sec = video_sec

                if writer is not None:
                    writer.write(annotated)
                frame_index += 1

        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if temp_file_path and os.path.exists(temp_file_path):
                os.remove(temp_file_path)

        overall_status = 'Accident' if len(logged_incidents) > 0 else 'Normal'
        return {
            'overall_status': overall_status,
            'video_source': resolved_name,
            'total_frames_processed': frame_index,
            'confirmed_accident_frames': confirmed_accident_frames,
            'total_incidents_logged': len(logged_incidents),
            'incidents': logged_incidents,
            'annotated_video_path': out_video_path,
            'diagnostics': diag_stats,
            'logs': {
                'csv': str(self.logger.csv_path),
                'json': str(self.logger.json_path),
                'sqlite': str(self.logger.db_path),
            }
        }


if __name__ == '__main__':
    config = SystemConfig()
    engine = TrafficAccidentEngine(config)
    sample_videos = [v for v in ['video_1.mp4', 'car-crash-5.mp4'] if Path(v).exists()]
    if sample_videos:
        res = engine.process_video(sample_videos[0])
        print(json.dumps(res, indent=2))
    else:
        print('Engine LIMBAD v8.2 siap. Panggil engine.process_video("path_video.mp4").')
