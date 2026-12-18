"""
PrismClean Studio — Slim, zero-dependency local Web Audit UI.

Strictly focused on:
1. Before / After A/B slice listening (RFC 9110 Range 206 streaming).
2. Trim-boundary & actual retained safety-collar waveform inspection.
3. Non-destructive quarantine review persisted to review_overrides.json.

Security & correctness guarantees:
- Loopback-only by default (127.0.0.1), Host header validation, Origin /
  Sec-Fetch-Site enforcement, per-session cryptographic CSRF token on POST,
  zero permissive CORS, and XSS-safe DOM rendering (textContent only).
- Untrusted-manifest path confinement: After audio must resolve inside
  <run_dir>/cleaned or <run_dir>/quarantine; Before source audio must be an
  allowed audio file inside validated source roots and match recorded
  source_sha256 (detecting missing or replaced sources cleanly).
- Exact analysis-timeline Before playback: reuses _decode_to_stereo_float()
  at metadata['sample_rate'] before slicing half-open [raw_start_samp, raw_end_samp),
  backed by a bounded-memory LRU cache.
"""

from __future__ import annotations

from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import io
import json
import os
import re
import secrets
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import unquote, urlparse
import wave
import numpy as np

from prismclean.adapters.audio import AUDIO_EXTS, _decode_to_stereo_float
from prismclean.core.review import (
    ReviewConflictError,
    ReviewOverrideStore,
    ValidatedManifest,
    compute_file_sha256,
    is_path_within,
    load_and_validate_manifest,
    resolve_effective_decisions,
    resolve_record_artifact_path,
)


_BROAD_FORBIDDEN_ROOTS = {
    "/",
    "/etc",
    "/private/etc",
    "/var",
    "/private/var",
    "/usr",
    "/bin",
    "/sbin",
    "/System",
    "/Users",
    "/home",
    os.path.realpath(os.path.expanduser("~")),
}


class BoundedByteLRUCache:
    """Thread-safe bounded-byte and bounded-count LRU cache."""

    def __init__(self, max_bytes: int = 64 * 1024 * 1024, max_items: int = 4):
        self.max_bytes = max(1024, int(max_bytes))
        self.max_items = max(1, int(max_items))
        self._lock = threading.Lock()
        self._items: "OrderedDict[Any, Tuple[Any, int]]" = OrderedDict()
        self._total_bytes = 0

    def get(self, key: Any) -> Optional[Any]:
        with self._lock:
            entry = self._items.get(key)
            if entry is None:
                return None
            self._items.move_to_end(key)
            return entry[0]

    def put(self, key: Any, value: Any, size_bytes: int) -> None:
        if size_bytes > self.max_bytes:
            return
        with self._lock:
            if key in self._items:
                _, old_sz = self._items.pop(key)
                self._total_bytes -= old_sz
            while self._items and (
                len(self._items) >= self.max_items
                or self._total_bytes + size_bytes > self.max_bytes
            ):
                _, (_, ev_sz) = self._items.popitem(last=False)
                self._total_bytes -= ev_sz
            self._items[key] = (value, size_bytes)
            self._total_bytes += size_bytes

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


def parse_byte_range(range_header: str, total_size: int) -> Optional[Tuple[int, int]]:
    """
    Parse a single RFC 9110 byte-range specifier against total_size.
    Returns (start, end) inclusive, or None if malformed/unsatisfiable.
    Supports:
      - bytes=start-end
      - bytes=start-
      - bytes=-suffix
    """
    if total_size <= 0 or not range_header:
        return None
    header = range_header.strip()
    if not header.lower().startswith("bytes="):
        return None
    spec = header[6:].strip()
    # Reject multi-range requests cleanly (not needed for <audio> seeking)
    if "," in spec or "-" not in spec:
        return None

    start_str, end_str = spec.split("-", 1)
    start_str = start_str.strip()
    end_str = end_str.strip()

    if start_str == "" and end_str == "":
        return None

    if start_str == "":
        # Suffix range: bytes=-N
        if not end_str.isdigit():
            return None
        suffix = int(end_str)
        if suffix <= 0:
            return None
        start = max(0, total_size - suffix)
        end = total_size - 1
        return (start, end)

    if not start_str.isdigit():
        return None
    start = int(start_str)
    if start >= total_size:
        return None

    if end_str == "":
        return (start, total_size - 1)

    if not end_str.isdigit():
        return None
    end = int(end_str)
    if end < start:
        return None
    return (start, min(end, total_size - 1))


def _encode_wav_bytes(audio: np.ndarray, sr: int) -> bytes:
    """Encode float32 mono [N] or stereo [N, 2] array to PCM16 WAV bytes in memory."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        nch = 1
    elif arr.ndim == 2 and arr.shape[1] in (1, 2):
        nch = arr.shape[1]
    else:
        raise ValueError(f"Unsupported audio array shape for WAV encoding: {arr.shape}")
    clipped = np.ascontiguousarray(np.clip(arr, -1.0, 1.0), dtype=np.float32)
    pcm = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(nch)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def _compute_waveform_peaks(audio: np.ndarray, num_bins: int = 240) -> List[List[float]]:
    """Compute compact [min, max] amplitude envelope across num_bins."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        # Use max-energy channel projection so anti-phase stereo stays visible
        mono_vis = np.where(
            np.abs(arr[:, 0]) >= np.abs(arr[:, 1]), arr[:, 0], arr[:, 1]
        )
    else:
        mono_vis = arr
    n = len(mono_vis)
    if n == 0:
        return []
    bins = max(1, min(num_bins, n))
    edges = np.linspace(0, n, bins + 1, dtype=np.int64)
    peaks: List[List[float]] = []
    for i in range(bins):
        seg = mono_vis[edges[i] : max(edges[i] + 1, edges[i + 1])]
        peaks.append([round(float(np.min(seg)), 4), round(float(np.max(seg)), 4)])
    return peaks


class StudioContext:
    """Core state, path confinement, bounded decoding cache, and review persistence."""

    def __init__(
        self,
        run_dir: str,
        *,
        allowed_source_roots: Optional[Sequence[str]] = None,
        decode_cache_bytes: int = 64 * 1024 * 1024,
        slice_cache_bytes: int = 16 * 1024 * 1024,
    ):
        self.manifest: ValidatedManifest = load_and_validate_manifest(run_dir)
        self.run_dir: str = self.manifest.run_dir
        self.review_store = ReviewOverrideStore(self.manifest)
        # Eagerly validate existing review_overrides.json (fail fast if stale/corrupt!)
        self.review_store.load()

        self.csrf_token: str = secrets.token_urlsafe(32)
        self.decode_cache = BoundedByteLRUCache(max_bytes=decode_cache_bytes, max_items=4)
        self.slice_wav_cache = BoundedByteLRUCache(max_bytes=slice_cache_bytes, max_items=16)

        # Build strict allowed roots for Before source audio access.
        # NEVER derive trust from manifest-controlled fields (e.g. manifest['input_root']).
        # By default, only files strictly inside run_dir are allowed; external source
        # audio requires explicit operator authorization via --source-root / allowed_source_roots.
        roots: List[str] = [os.path.realpath(self.run_dir)]
        if allowed_source_roots:
            for r in allowed_source_roots:
                real_r = os.path.realpath(os.path.abspath(r))
                if os.path.exists(real_r) and real_r not in _BROAD_FORBIDDEN_ROOTS:
                    if real_r not in roots:
                        roots.append(real_r)
        self.allowed_source_roots: List[str] = roots
        self._explicit_source_roots: bool = bool(allowed_source_roots)

    def resolve_after_audio_path(self, record_id: str) -> Tuple[str, Optional[str]]:
        """
        Validate & resolve exported After WAV path using the shared confinement
        resolver (rejecting symlinked cleaned/quarantine dirs or escaped files).
        """
        rec = self.manifest.records_by_id.get(record_id)
        if rec is None:
            return "not_found", None
        return resolve_record_artifact_path(rec, self.run_dir)

    def validate_before_source(self, record_id: str) -> Tuple[str, Optional[str], Optional[Dict[str, Any]]]:
        """
        Validate Before source audio provenance & operator-authorized confinement.
        Returns (status, real_source_path, record) where status is:
          'ok' | 'not_found' | 'unavailable' | 'stale_source' | 'unauthorized_source' | 'disallowed'
        """
        rec = self.manifest.records_by_id.get(record_id)
        if rec is None:
            return "not_found", None, None

        meta = rec.get("metadata") or {}
        src = meta.get("source_path")
        if not isinstance(src, str) or not src.strip():
            return "unavailable", None, rec

        # Check confinement BEFORE touching/leaking existence of unauthorized external paths
        src_abs = os.path.abspath(src)
        real_src = os.path.realpath(src_abs)
        in_allowed_root = any(is_path_within(real_src, r) for r in self.allowed_source_roots)
        if not in_allowed_root:
            if not self._explicit_source_roots:
                return "unauthorized_source", None, rec
            return "disallowed", None, rec

        # Reject symlinks whose link itself or target escapes allowed roots
        if os.path.islink(src_abs):
            if not any(is_path_within(real_src, r) for r in self.allowed_source_roots):
                return "disallowed", None, rec

        if not os.path.exists(real_src):
            return "unavailable", None, rec
        if not os.path.isfile(real_src):
            return "disallowed", None, rec
        if os.path.splitext(real_src)[1].lower() not in AUDIO_EXTS:
            return "disallowed", None, rec

        expected_sha = meta.get("source_sha256")
        if isinstance(expected_sha, str) and expected_sha:
            try:
                cur_sha = compute_file_sha256(real_src)
            except OSError:
                return "unavailable", None, rec
            if cur_sha != expected_sha:
                return "stale_source", None, rec

        return "ok", real_src, rec

    def _get_decoded_source(self, real_src: str, target_sr: int, cache_token: str) -> Tuple[np.ndarray, int]:
        key = (real_src, cache_token, int(target_sr))
        cached = self.decode_cache.get(key)
        if cached is not None:
            return cached
        stereo, sr = _decode_to_stereo_float(real_src, target_sr=target_sr)
        self.decode_cache.put(key, (stereo, sr), int(stereo.nbytes))
        return stereo, sr

    def load_before_slice_array(self, record_id: str) -> Tuple[str, Optional[np.ndarray], int]:
        """
        Return (status, stereo_slice [L, 2], sample_rate) on the exact analysis timeline
        using half-open [raw_start_samp, raw_end_samp) sample indexing.
        """
        status, real_src, rec = self.validate_before_source(record_id)
        if status != "ok" or real_src is None or rec is None:
            return status, None, 0

        meta = rec.get("metadata") or {}
        sr = int(meta.get("sample_rate") or 44100)
        s0 = int(meta.get("raw_start_samp", 0))
        s1 = int(meta.get("raw_end_samp", 0))
        if sr <= 0 or s0 < 0 or s1 <= s0:
            return "unavailable", None, sr

        st = os.stat(real_src)
        cache_token = str(meta.get("source_sha256") or f"{st.st_size}:{st.st_mtime_ns}")
        stereo, dec_sr = self._get_decoded_source(real_src, sr, cache_token)
        if dec_sr != sr or s0 >= len(stereo):
            return "stale_source", None, dec_sr
        seg = stereo[s0 : min(s1, len(stereo))]
        if len(seg) == 0:
            return "stale_source", None, dec_sr
        return "ok", seg, dec_sr

    def get_before_wav_bytes(self, record_id: str) -> Tuple[str, Optional[bytes]]:
        status, real_src, rec = self.validate_before_source(record_id)
        if status != "ok" or real_src is None or rec is None:
            return status, None
        meta = rec.get("metadata") or {}
        st = os.stat(real_src)
        cache_key = (
            record_id,
            real_src,
            str(meta.get("source_sha256") or f"{st.st_size}:{st.st_mtime_ns}"),
            int(meta.get("raw_start_samp", 0)),
            int(meta.get("raw_end_samp", 0)),
        )
        cached_bytes = self.slice_wav_cache.get(cache_key)
        if cached_bytes is not None:
            return "ok", cached_bytes

        arr_status, seg, sr = self.load_before_slice_array(record_id)
        if arr_status != "ok" or seg is None:
            return arr_status, None
        wav_bytes = _encode_wav_bytes(seg, sr)
        self.slice_wav_cache.put(cache_key, wav_bytes, len(wav_bytes))
        return "ok", wav_bytes

    def build_state_payload(self) -> Dict[str, Any]:
        decisions, ov_state = resolve_effective_decisions(
            self.manifest, use_overrides=True, overrides_path=self.review_store.overrides_path
        )
        records_out: List[Dict[str, Any]] = []
        kept_cnt = 0
        quar_cnt = 0
        for d in decisions:
            if d.effective_status == "keep":
                kept_cnt += 1
            else:
                quar_cnt += 1
            rec = d.record
            meta = rec.get("metadata") or {}
            records_out.append(
                {
                    "id": d.record_id,
                    "source": rec.get("source", ""),
                    "original_status": d.original_status,
                    "override_decision": d.override_decision,
                    "override_note": d.override_note,
                    "effective_status": d.effective_status,
                    "promoted_from_quarantine": d.promoted_from_quarantine,
                    "rejected_from_clean": d.rejected_from_clean,
                    "quality_score": rec.get("quality_score"),
                    "anomaly_score": rec.get("anomaly_score"),
                    "reasons": rec.get("reasons", []),
                    "repair_notes": rec.get("repair_notes", []),
                    "features": rec.get("features", {}),
                    "metadata": {
                        "sample_rate": meta.get("sample_rate"),
                        "decoder_backend": meta.get("decoder_backend"),
                        "raw_start_samp": meta.get("raw_start_samp"),
                        "raw_end_samp": meta.get("raw_end_samp"),
                        "raw_start_sec": meta.get("raw_start_sec"),
                        "raw_end_sec": meta.get("raw_end_sec"),
                        "raw_duration_sec": meta.get("raw_duration_sec"),
                        "trimmed": bool(meta.get("trimmed", False)),
                        "trim_head_samp": meta.get("trim_head_samp", 0),
                        "trim_tail_samp": meta.get("trim_tail_samp", 0),
                        "trim_head_sec": meta.get("trim_head_sec", 0.0),
                        "trim_tail_sec": meta.get("trim_tail_sec", 0.0),
                        "trim_pad_sec": meta.get("trim_pad_sec", 0.0),
                        "trim_pad_samp": meta.get("trim_pad_samp", 0),
                        "trimmed_start_samp": meta.get("trimmed_start_samp"),
                        "trimmed_end_samp": meta.get("trimmed_end_samp"),
                        "trim_detected_start_samp": meta.get("trim_detected_start_samp"),
                        "trim_detected_end_samp": meta.get("trim_detected_end_samp"),
                        "actual_trim_pad_head_samp": meta.get("actual_trim_pad_head_samp"),
                        "actual_trim_pad_tail_samp": meta.get("actual_trim_pad_tail_samp"),
                        "duration_sec": meta.get("duration_sec"),
                        "speaker_backend": meta.get("speaker_backend"),
                        "speaker_similarity": meta.get("speaker_similarity"),
                        "speaker_min_sim": meta.get("speaker_min_sim"),
                        "speaker_outlier": bool(meta.get("speaker_outlier", False)),
                        "speaker_is_neural_verification": meta.get("speaker_is_neural_verification"),
                    },
                }
            )

        return {
            "domain": self.manifest.raw.get("domain", "audio_vocal"),
            "manifest_sha256": self.manifest.manifest_sha256,
            "revision": ov_state["revision"],
            "updated_at": ov_state["updated_at"],
            "summary": {
                "total": len(decisions),
                "effective_keep": kept_cnt,
                "effective_quarantine": quar_cnt,
                "override_count": len(ov_state["overrides"]),
                "mean_quality": self.manifest.raw.get("mean_quality"),
                "kept_mean_quality": self.manifest.raw.get("kept_mean_quality"),
                "speaker_filter": (self.manifest.raw.get("adapter_config") or {}).get("speaker_filter"),
            },
            "records": records_out,
        }

    def build_waveform_payload(self, record_id: str) -> Tuple[int, Dict[str, Any]]:
        rec = self.manifest.records_by_id.get(record_id)
        if rec is None:
            return HTTPStatus.NOT_FOUND, {"error": f"Unknown record_id: {record_id}"}

        meta = rec.get("metadata") or {}
        sr = int(meta.get("sample_rate") or 44100)
        raw_s = int(meta.get("raw_start_samp", 0))
        raw_e = int(meta.get("raw_end_samp", 0))
        raw_len = max(0, raw_e - raw_s)
        trim_head = int(meta.get("trim_head_samp", 0))
        trim_tail = int(meta.get("trim_tail_samp", 0))
        trimmed_s = int(meta.get("trimmed_start_samp", raw_s + trim_head))
        trimmed_e = int(meta.get("trimmed_end_samp", raw_e - trim_tail))

        det_s_abs = meta.get("trim_detected_start_samp")
        det_e_abs = meta.get("trim_detected_end_samp")
        if det_s_abs is None:
            det_s_abs = meta.get("vad_detected_start_samp", trimmed_s)
        if det_e_abs is None:
            det_e_abs = meta.get("vad_detected_end_samp", trimmed_e)

        det_s_local = max(0, min(raw_len, int(det_s_abs) - raw_s))
        det_e_local = max(det_s_local, min(raw_len, int(det_e_abs) - raw_s))
        actual_pad_head = max(0, det_s_local - trim_head)
        actual_pad_tail = max(0, (raw_len - trim_tail) - det_e_local)

        after_status, after_path = self.resolve_after_audio_path(record_id)
        after_channels = 0
        after_nframes = 0
        after_peaks: List[List[float]] = []
        if after_status == "ok" and after_path is not None:
            try:
                with wave.open(after_path, "rb") as w:
                    after_channels = w.getnchannels()
                    after_nframes = w.getnframes()
                    sw = w.getsampwidth()
                    raw_b = w.readframes(after_nframes)
                if sw == 2 and after_nframes > 0:
                    pcm = np.frombuffer(raw_b, dtype=np.int16).astype(np.float32) / 32768.0
                    arr = pcm if after_channels == 1 else pcm.reshape(-1, after_channels)
                    after_peaks = _compute_waveform_peaks(arr, num_bins=240)
            except Exception:
                after_status = "unavailable"

        before_status, before_seg, _ = self.load_before_slice_array(record_id)
        before_peaks: List[List[float]] = []
        waveform_source = "none"
        if before_status == "ok" and before_seg is not None:
            before_peaks = _compute_waveform_peaks(before_seg, num_bins=240)
            waveform_source = "before"
        elif after_peaks:
            waveform_source = "after"

        return HTTPStatus.OK, {
            "id": record_id,
            "original_status": rec.get("status"),
            "quarantine_preserved_stereo": (rec.get("status") == "quarantine" and after_channels == 2),
            "sample_rate": sr,
            "before_status": before_status,
            "after_status": after_status,
            "after_channels": after_channels,
            "after_nframes": after_nframes,
            "waveform_source": waveform_source,
            "peaks": before_peaks if waveform_source == "before" else after_peaks,
            "boundaries": {
                "raw_start_samp": raw_s,
                "raw_end_samp": raw_e,
                "raw_length_samp": raw_len,
                "trimmed": bool(meta.get("trimmed", False)),
                "trim_head_samp": trim_head,
                "trim_tail_samp": trim_tail,
                "trimmed_start_samp": trimmed_s,
                "trimmed_end_samp": trimmed_e,
                "trim_detected_start_samp": int(det_s_abs),
                "trim_detected_end_samp": int(det_e_abs),
                "local_kept_start_samp": trim_head,
                "local_kept_end_samp": max(trim_head, raw_len - trim_tail),
                "local_detected_start_samp": det_s_local,
                "local_detected_end_samp": det_e_local,
                "configured_trim_pad_sec": float(meta.get("trim_pad_sec", 0.0)),
                "configured_trim_pad_samp": int(meta.get("trim_pad_samp", 0)),
                "actual_trim_pad_head_samp": actual_pad_head,
                "actual_trim_pad_tail_samp": actual_pad_tail,
            },
        }


def _render_studio_html(csrf_token: str) -> bytes:
    """Return standalone, zero-CDN, XSS-safe Studio HTML page."""
    # Escape token conservatively (urlsafe base64 has only [A-Za-z0-9_-])
    safe_token = re.sub(r"[^A-Za-z0-9_-]", "", csrf_token)
    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <meta name="prismclean-csrf" content="{safe_token}" />
  <title>PrismClean Studio · Non-Destructive Audio Audit</title>
  <style>
    * {{ box-sizing: border-box; }}
    :root {{
      --bg: #020617; --panel: #0f172a; --sub: #0b1224; --border: #1e293b;
      --text: #e2e8f0; --muted: #94a3b8; --keep: #34d399; --quar: #fb7185;
      --warn: #fbbf24; --accent: #6366f1;
    }}
    body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column; overflow: hidden; }}
    header {{ display: flex; justify-content: space-between; align-items: center; padding: 10px 16px; border-bottom: 1px solid var(--border); background: var(--panel); gap: 12px; flex-wrap: wrap; }}
    .brand {{ font-weight: 700; font-size: 15px; letter-spacing: 0.02em; }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }}
    .muted {{ color: var(--muted); font-size: 12px; }}
    .stats {{ display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }}
    .stat-pill {{ padding: 4px 10px; border-radius: 999px; background: var(--sub); border: 1px solid var(--border); font-size: 12px; }}
    main {{ flex: 1; display: grid; grid-template-columns: 350px 1fr; min-height: 0; }}
    .sidebar {{ border-right: 1px solid var(--border); display: flex; flex-direction: column; min-height: 0; background: #070d1d; }}
    .controls {{ padding: 10px; border-bottom: 1px solid var(--border); display: flex; flex-direction: column; gap: 8px; }}
    .controls input, .controls select {{ width: 100%; background: var(--sub); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 7px 10px; font-size: 13px; }}
    .filters {{ display: flex; flex-wrap: wrap; gap: 6px; }}
    .fbtn {{ background: var(--sub); color: var(--muted); border: 1px solid var(--border); border-radius: 999px; padding: 4px 9px; font-size: 11px; cursor: pointer; }}
    .fbtn.active {{ background: rgba(99,102,241,.2); color: #c7d2fe; border-color: var(--accent); }}
    .list {{ flex: 1; overflow-y: auto; }}
    .row {{ padding: 10px 12px; border-bottom: 1px solid var(--border); cursor: pointer; display: flex; flex-direction: column; gap: 4px; }}
    .row:hover {{ background: rgba(30,41,59,.45); }}
    .row.selected {{ background: rgba(99,102,241,.16); border-left: 3px solid var(--accent); }}
    .row-top {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; }}
    .pill {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }}
    .pill.keep {{ background: rgba(16,185,129,.16); color: #6ee7b7; border: 1px solid rgba(16,185,129,.35); }}
    .pill.quar {{ background: rgba(244,63,94,.16); color: #fda4af; border: 1px solid rgba(244,63,94,.35); }}
    .pill.ov {{ background: rgba(251,191,36,.16); color: #fde68a; border: 1px solid rgba(251,191,36,.35); }}
    .detail {{ overflow-y: auto; padding: 18px 22px; display: flex; flex-direction: column; gap: 14px; }}
    .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; }}
    .card h3 {{ margin: 0 0 10px; font-size: 13px; color: #cbd5e1; text-transform: uppercase; letter-spacing: 0.04em; }}
    .ab-row {{ display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-bottom: 10px; }}
    .btn {{ background: var(--sub); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 7px 12px; font-size: 13px; cursor: pointer; }}
    .btn:hover {{ border-color: #475569; }}
    .btn.primary {{ background: rgba(99,102,241,.22); border-color: var(--accent); color: #e0e7ff; }}
    .btn.keep {{ background: rgba(16,185,129,.18); border-color: rgba(16,185,129,.45); color: #6ee7b7; }}
    .btn.quar {{ background: rgba(244,63,94,.18); border-color: rgba(244,63,94,.45); color: #fda4af; }}
    audio {{ width: 100%; height: 38px; }}
    canvas {{ width: 100%; height: 150px; display: block; background: var(--sub); border: 1px solid var(--border); border-radius: 8px; }}
    .legend {{ display: flex; gap: 14px; flex-wrap: wrap; margin-top: 8px; font-size: 11px; color: var(--muted); }}
    .swatch {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; vertical-align: middle; }}
    .kv-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 8px; }}
    .kv {{ background: var(--sub); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; }}
    .kv .k {{ font-size: 11px; color: var(--muted); }}
    .kv .v {{ font-size: 13px; font-weight: 600; margin-top: 2px; }}
    .tags {{ display: flex; flex-wrap: wrap; gap: 6px; }}
    .tag {{ background: var(--sub); border: 1px solid var(--border); border-radius: 6px; padding: 4px 8px; font-size: 12px; }}
    .note-input {{ flex: 1; min-width: 220px; background: var(--sub); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 7px 10px; font-size: 13px; }}
    .banner {{ padding: 8px 12px; border-radius: 8px; font-size: 12px; border: 1px solid var(--border); background: var(--sub); }}
    .banner.warn {{ border-color: rgba(251,191,36,.4); color: #fde68a; background: rgba(251,191,36,.1); }}
    .banner.err {{ border-color: rgba(244,63,94,.4); color: #fda4af; background: rgba(244,63,94,.12); }}
    @media (max-width: 860px) {{ main {{ grid-template-columns: 1fr; grid-template-rows: 42vh 1fr; }} }}
  </style>
</head>
<body>
  <header>
    <div>
      <div class="brand">PrismClean Studio</div>
      <div class="muted mono" id="manifestInfo">Loading manifest...</div>
    </div>
    <div class="stats" id="summaryStats"></div>
  </header>
  <main>
    <aside class="sidebar">
      <div class="controls">
        <input type="text" id="searchInput" placeholder="Filter by slice ID or source..." />
        <select id="sortSelect">
          <option value="default">Sort: Manifest Order</option>
          <option value="quality_asc">Sort: Lowest Quality First</option>
          <option value="quality_desc">Sort: Highest Quality First</option>
          <option value="speaker_asc">Sort: Lowest Speaker Sim First</option>
          <option value="trim_desc">Sort: Largest Trim Delta First</option>
        </select>
        <div class="filters" id="filterBar"></div>
      </div>
      <div class="list" id="sliceList"></div>
    </aside>
    <section class="detail" id="detailPane">
      <div class="muted">Select a slice on the left to inspect Before/After audio, trim boundaries, and quarantine status.</div>
    </section>
  </main>
<script>
(() => {{
  const CSRF = document.querySelector('meta[name="prismclean-csrf"]').content;
  let state = null;
  let selectedId = null;
  let activeFilter = 'all';
  let activePlayerMode = 'after';
  let currentWaveform = null;
  let audioEl = null;

  const FILTERS = [
    ['all', 'All'],
    ['keep', 'Kept'],
    ['quarantine', 'Quarantined'],
    ['trimmed', 'Trimmed'],
    ['speaker', 'Speaker Outliers'],
    ['overridden', 'Overridden'],
  ];

  function el(tag, attrs, text) {{
    const node = document.createElement(tag);
    if (attrs) {{
      for (const [k, v] of Object.entries(attrs)) {{
        if (k === 'class') node.className = v;
        else node.setAttribute(k, v);
      }}
    }}
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }}

  async function fetchState() {{
    const res = await fetch('/api/state', {{ credentials: 'same-origin' }});
    if (!res.ok) throw new Error('Failed to load Studio state: ' + res.status);
    state = await res.json();
    renderHeader();
    renderFilters();
    renderList();
    if (!selectedId && state.records.length > 0) {{
      selectSlice(state.records[0].id);
    }} else if (selectedId) {{
      renderDetail(selectedId, false);
    }}
  }}

  function renderHeader() {{
    const mi = document.getElementById('manifestInfo');
    mi.textContent = 'Manifest ' + state.manifest_sha256.slice(0, 12) + ' · rev ' + state.revision;
    const stats = document.getElementById('summaryStats');
    stats.textContent = '';
    const s = state.summary;
    stats.appendChild(el('span', {{ class: 'stat-pill mono' }}, 'Total: ' + s.total));
    stats.appendChild(el('span', {{ class: 'stat-pill mono' }}, 'Kept: ' + s.effective_keep));
    stats.appendChild(el('span', {{ class: 'stat-pill mono' }}, 'Quarantined: ' + s.effective_quarantine));
    stats.appendChild(el('span', {{ class: 'stat-pill mono' }}, 'Overrides: ' + s.override_count));
  }}

  function renderFilters() {{
    const bar = document.getElementById('filterBar');
    bar.textContent = '';
    for (const [key, label] of FILTERS) {{
      const b = el('button', {{ class: 'fbtn' + (activeFilter === key ? ' active' : '') }}, label);
      b.addEventListener('click', () => {{ activeFilter = key; renderFilters(); renderList(); }});
      bar.appendChild(b);
    }}
  }}

  function getFilteredRecords() {{
    const q = document.getElementById('searchInput').value.trim().toLowerCase();
    const sortBy = document.getElementById('sortSelect').value;
    let items = state.records.filter(r => {{
      if (activeFilter === 'keep' && r.effective_status !== 'keep') return false;
      if (activeFilter === 'quarantine' && r.effective_status !== 'quarantine') return false;
      if (activeFilter === 'trimmed' && !r.metadata.trimmed) return false;
      if (activeFilter === 'speaker' && !r.metadata.speaker_outlier) return false;
      if (activeFilter === 'overridden' && !r.override_decision) return false;
      if (q && !r.id.toLowerCase().includes(q) && !r.source.toLowerCase().includes(q)) return false;
      return true;
    }});
    if (sortBy === 'quality_asc') items.sort((a, b) => (a.quality_score ?? 0) - (b.quality_score ?? 0));
    else if (sortBy === 'quality_desc') items.sort((a, b) => (b.quality_score ?? 0) - (a.quality_score ?? 0));
    else if (sortBy === 'speaker_asc') items.sort((a, b) => (a.metadata.speaker_similarity ?? 2) - (b.metadata.speaker_similarity ?? 2));
    else if (sortBy === 'trim_desc') items.sort((a, b) => ((b.metadata.trim_head_sec || 0) + (b.metadata.trim_tail_sec || 0)) - ((a.metadata.trim_head_sec || 0) + (a.metadata.trim_tail_sec || 0)));
    return items;
  }}

  function renderList() {{
    const list = document.getElementById('sliceList');
    list.textContent = '';
    const items = getFilteredRecords();
    if (!items.length) {{
      list.appendChild(el('div', {{ class: 'muted', style: 'padding:14px;' }}, 'No matching slices.'));
      return;
    }}
    for (const r of items) {{
      const row = el('div', {{ class: 'row' + (r.id === selectedId ? ' selected' : '') }});
      const top = el('div', {{ class: 'row-top' }});
      top.appendChild(el('span', {{ class: 'mono' }}, r.id));
      const badgeWrap = el('span', null);
      if (r.override_decision) badgeWrap.appendChild(el('span', {{ class: 'pill ov', style: 'margin-right:4px;' }}, 'OVR'));
      badgeWrap.appendChild(el('span', {{ class: 'pill ' + (r.effective_status === 'keep' ? 'keep' : 'quar') }}, r.effective_status === 'keep' ? 'Keep' : 'Quarantine'));
      top.appendChild(badgeWrap);
      row.appendChild(top);

      const metaLine = el('div', {{ class: 'muted mono' }});
      const parts = [r.source, 'Q=' + (r.quality_score ?? '-'), (r.metadata.duration_sec ?? '-') + 's'];
      if (r.metadata.speaker_similarity !== null && r.metadata.speaker_similarity !== undefined) {{
        parts.push('Spk=' + r.metadata.speaker_similarity);
      }}
      metaLine.textContent = parts.join(' · ');
      row.appendChild(metaLine);
      row.addEventListener('click', () => selectSlice(r.id));
      list.appendChild(row);
    }}
  }}

  async function selectSlice(id) {{
    selectedId = id;
    renderList();
    await renderDetail(id, true);
  }}

  function drawWaveform(canvas, wf, progressFrac) {{
    const ctx = canvas.getContext('2d');
    const W = canvas.width = canvas.clientWidth * (window.devicePixelRatio || 1);
    const H = canvas.height = canvas.clientHeight * (window.devicePixelRatio || 1);
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = '#0b1224';
    ctx.fillRect(0, 0, W, H);

    const b = wf.boundaries;
    const rawLen = Math.max(1, b.raw_length_samp || 1);
    const xOf = (s) => Math.max(0, Math.min(W, (s / rawLen) * W));

    if (wf.waveform_source === 'before') {{
      const keptS = xOf(b.local_kept_start_samp);
      const keptE = xOf(b.local_kept_end_samp);
      const detS = xOf(b.local_detected_start_samp);
      const detE = xOf(b.local_detected_end_samp);

      // Trimmed head & tail regions (rose)
      ctx.fillStyle = 'rgba(244, 63, 94, 0.22)';
      if (keptS > 0) ctx.fillRect(0, 0, keptS, H);
      if (keptE < W) ctx.fillRect(keptE, 0, W - keptE, H);

      // Actual retained safety collar regions (amber)
      ctx.fillStyle = 'rgba(251, 191, 36, 0.22)';
      if (detS > keptS) ctx.fillRect(keptS, 0, detS - keptS, H);
      if (keptE > detE) ctx.fillRect(detE, 0, keptE - detE, H);

      // Core kept region (subtle emerald tint)
      ctx.fillStyle = 'rgba(16, 185, 129, 0.08)';
      ctx.fillRect(detS, 0, Math.max(0, detE - detS), H);
    }}

    const peaks = wf.peaks || [];
    const midY = H / 2;
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = Math.max(1, W / Math.max(1, peaks.length) * 0.7);
    for (let i = 0; i < peaks.length; i++) {{
      const x = (i + 0.5) / peaks.length * W;
      const yMin = midY - peaks[i][1] * (H * 0.44);
      const yMax = midY - peaks[i][0] * (H * 0.44);
      ctx.beginPath();
      ctx.moveTo(x, yMin);
      ctx.lineTo(x, Math.max(yMin + 1, yMax));
      ctx.stroke();
    }}

    if (progressFrac !== null && progressFrac >= 0 && progressFrac <= 1) {{
      let px = progressFrac * W;
      if (activePlayerMode === 'after' && wf.waveform_source === 'before') {{
        const keptS = xOf(b.local_kept_start_samp);
        const keptE = xOf(b.local_kept_end_samp);
        px = keptS + progressFrac * Math.max(0, keptE - keptS);
      }}
      ctx.strokeStyle = '#f8fafc';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, H);
      ctx.stroke();
    }}
  }}

  async function renderDetail(id, reloadWaveform) {{
    const rec = state.records.find(r => r.id === id);
    if (!rec) return;
    if (reloadWaveform || !currentWaveform || currentWaveform.id !== id) {{
      const res = await fetch('/api/waveform/' + encodeURIComponent(id), {{ credentials: 'same-origin' }});
      currentWaveform = res.ok ? await res.json() : null;
    }}
    const pane = document.getElementById('detailPane');
    pane.textContent = '';

    // Header card
    const hdr = el('div', {{ class: 'card' }});
    const top = el('div', {{ style: 'display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;' }});
    top.appendChild(el('div', {{ class: 'mono', style: 'font-size:16px;font-weight:700;' }}, rec.id));
    const pills = el('div', {{ class: 'tags' }});
    pills.appendChild(el('span', {{ class: 'pill ' + (rec.effective_status === 'keep' ? 'keep' : 'quar') }}, 'Effective: ' + rec.effective_status));
    pills.appendChild(el('span', {{ class: 'tag mono' }}, 'Original: ' + rec.original_status));
    if (rec.override_decision) pills.appendChild(el('span', {{ class: 'pill ov' }}, 'Override: ' + rec.override_decision));
    top.appendChild(pills);
    hdr.appendChild(top);
    hdr.appendChild(el('div', {{ class: 'muted mono', style: 'margin-top:6px;' }}, 'Source: ' + rec.source + ' · SR: ' + rec.metadata.sample_rate + ' Hz · Decoder: ' + (rec.metadata.decoder_backend || 'unknown')));
    pane.appendChild(hdr);

    // Before/After Player & Waveform Card
    const playerCard = el('div', {{ class: 'card' }});
    playerCard.appendChild(el('h3', null, 'Before / After Listening & Trim Boundaries'));

    if (currentWaveform && currentWaveform.before_status !== 'ok') {{
      let msg;
      if (currentWaveform.before_status === 'stale_source') {{
        msg = 'Original source file changed since extraction (SHA-256 mismatch); Before audio disabled to avoid misalignment. After audio remains playable.';
      }} else if (currentWaveform.before_status === 'unauthorized_source') {{
        msg = 'Before raw-source playback requires explicit --source-root <raw_dir> authorization when launching prismclean studio. After audio remains playable.';
      }} else {{
        msg = 'Original source audio unavailable (' + currentWaveform.before_status + '). After audio remains playable.';
      }}
      playerCard.appendChild(el('div', {{ class: 'banner warn', style: 'margin-bottom:10px;' }}, msg));
      activePlayerMode = 'after';
    }}
    if (currentWaveform && currentWaveform.quarantine_preserved_stereo) {{
      playerCard.appendChild(el('div', {{ class: 'banner', style: 'margin-bottom:10px;' }}, 'Quarantined slice playback preserves original stereo channels (L/R) so phase-inverted or wide-harmony issues remain audible.'));
    }}

    const abRow = el('div', {{ class: 'ab-row' }});
    const btnBefore = el('button', {{ class: 'btn' + (activePlayerMode === 'before' ? ' primary' : '') }}, 'Before (Raw Analysis Span)');
    const afterLabel = currentWaveform && currentWaveform.quarantine_preserved_stereo ? 'After (Quarantined Stereo)' : 'After (Cleaned & Trimmed)';
    const btnAfter = el('button', {{ class: 'btn' + (activePlayerMode === 'after' ? ' primary' : '') }}, afterLabel);
    if (!currentWaveform || currentWaveform.before_status !== 'ok') btnBefore.disabled = true;
    abRow.appendChild(btnBefore);
    abRow.appendChild(btnAfter);
    playerCard.appendChild(abRow);

    audioEl = el('audio', {{ controls: 'controls', preload: 'metadata' }});
    const setAudioMode = (mode) => {{
      activePlayerMode = mode;
      btnBefore.className = 'btn' + (mode === 'before' ? ' primary' : '');
      btnAfter.className = 'btn' + (mode === 'after' ? ' primary' : '');
      audioEl.src = '/api/audio/' + encodeURIComponent(id) + '/' + mode;
    }};
    btnBefore.addEventListener('click', () => setAudioMode('before'));
    btnAfter.addEventListener('click', () => setAudioMode('after'));
    setAudioMode(activePlayerMode);
    playerCard.appendChild(audioEl);

    const canvas = el('canvas', {{ style: 'margin-top:10px;' }});
    playerCard.appendChild(canvas);

    const legend = el('div', {{ class: 'legend' }});
    const addLeg = (color, label) => {{
      const s = el('span');
      const sw = el('span', {{ class: 'swatch' }});
      sw.style.background = color;
      s.appendChild(sw);
      s.appendChild(document.createTextNode(label));
      legend.appendChild(s);
    }};
    addLeg('rgba(244,63,94,.65)', 'Trimmed Head/Tail');
    addLeg('rgba(251,191,36,.65)', 'Actual Retained Safety Collar');
    addLeg('rgba(16,185,129,.45)', 'Detected Vocal Core');
    playerCard.appendChild(legend);
    pane.appendChild(playerCard);

    if (currentWaveform) {{
      requestAnimationFrame(() => drawWaveform(canvas, currentWaveform, 0));
      audioEl.addEventListener('timeupdate', () => {{
        const frac = audioEl.duration > 0 ? audioEl.currentTime / audioEl.duration : 0;
        drawWaveform(canvas, currentWaveform, frac);
      }});
    }}

    // Boundary Sample Coordinates Card
    if (currentWaveform) {{
      const b = currentWaveform.boundaries;
      const sr = currentWaveform.sample_rate || 44100;
      const bCard = el('div', {{ class: 'card' }});
      bCard.appendChild(el('h3', null, 'Reversible Sample Boundaries (Analysis Timeline)'));
      const grid = el('div', {{ class: 'kv-grid' }});
      const addKv = (k, v) => {{
        const box = el('div', {{ class: 'kv' }});
        box.appendChild(el('div', {{ class: 'k' }}, k));
        box.appendChild(el('div', {{ class: 'v mono' }}, v));
        grid.appendChild(box);
      }};
      addKv('Raw Span [start, end)', '[' + b.raw_start_samp + ', ' + b.raw_end_samp + ')');
      addKv('Trimmed Span [start, end)', '[' + b.trimmed_start_samp + ', ' + b.trimmed_end_samp + ')');
      addKv('Trim Head / Tail', '-' + b.trim_head_samp + ' / -' + b.trim_tail_samp + ' samp');
      addKv('Configured Collar', Math.round(b.configured_trim_pad_sec * 1000) + ' ms (' + b.configured_trim_pad_samp + ' samp)');
      addKv('Actual Retained Collar', (b.actual_trim_pad_head_samp / sr * 1000).toFixed(1) + ' ms head / ' + (b.actual_trim_pad_tail_samp / sr * 1000).toFixed(1) + ' ms tail');
      addKv('Output Channels / Frames', currentWaveform.after_channels + ' ch · ' + currentWaveform.after_nframes + ' frames');
      bCard.appendChild(grid);
      pane.appendChild(bCard);
    }}

    // Quarantine Review & Override Card
    const revCard = el('div', {{ class: 'card' }});
    revCard.appendChild(el('h3', null, 'Non-Destructive Human Review Override'));
    const statusBox = el('div', {{ id: 'reviewFeedback' }});
    revCard.appendChild(statusBox);

    const reasonsWrap = el('div', {{ class: 'tags', style: 'margin-bottom:10px;' }});
    for (const r of (rec.reasons || [])) reasonsWrap.appendChild(el('span', {{ class: 'tag' }}, r));
    for (const n of (rec.repair_notes || [])) reasonsWrap.appendChild(el('span', {{ class: 'tag' }}, n));
    if (!reasonsWrap.childNodes.length) reasonsWrap.appendChild(el('span', {{ class: 'muted' }}, 'No quarantine flags.'));
    revCard.appendChild(reasonsWrap);

    const actRow = el('div', {{ class: 'ab-row' }});
    const noteInput = el('input', {{ class: 'note-input', type: 'text', placeholder: 'Optional review note (saved to review_overrides.json)...' }});
    noteInput.value = rec.override_note || '';
    const btnKeep = el('button', {{ class: 'btn keep' }}, 'Approve / Keep');
    const btnQuar = el('button', {{ class: 'btn quar' }}, 'Move to Quarantine');
    const btnReset = el('button', {{ class: 'btn' }}, 'Reset to Auto');
    actRow.appendChild(noteInput);
    actRow.appendChild(btnKeep);
    actRow.appendChild(btnQuar);
    actRow.appendChild(btnReset);
    revCard.appendChild(actRow);

    async function submitOverride(decision) {{
      const res = await fetch('/api/review', {{
        method: 'POST',
        credentials: 'same-origin',
        headers: {{
          'Content-Type': 'application/json',
          'X-PrismClean-Token': CSRF,
        }},
        body: JSON.stringify({{
          record_id: rec.id,
          decision: decision,
          note: noteInput.value,
          expected_revision: state.revision,
        }}),
      }});
      const body = await res.json();
      if (res.status === 409) {{
        statusBox.className = 'banner err';
        statusBox.textContent = 'Revision conflict detected (updated in another tab). Reloading latest state...';
        await fetchState();
        return;
      }}
      if (!res.ok) {{
        statusBox.className = 'banner err';
        statusBox.textContent = body.error || ('Error ' + res.status);
        return;
      }}
      await fetchState();
    }}
    btnKeep.addEventListener('click', () => submitOverride('keep'));
    btnQuar.addEventListener('click', () => submitOverride('quarantine'));
    btnReset.addEventListener('click', () => submitOverride('reset'));
    pane.appendChild(revCard);

    // Features Card
    const fCard = el('div', {{ class: 'card' }});
    fCard.appendChild(el('h3', null, 'Acoustic Quality & Speaker Metrics'));
    const fGrid = el('div', {{ class: 'kv-grid' }});
    const addF = (k, v) => {{
      const box = el('div', {{ class: 'kv' }});
      box.appendChild(el('div', {{ class: 'k' }}, k));
      box.appendChild(el('div', {{ class: 'v mono' }}, v));
      fGrid.appendChild(box);
    }};
    addF('Quality Score', rec.quality_score + ' / 100');
    addF('Anomaly Score', rec.anomaly_score);
    if (rec.metadata.speaker_backend) {{
      addF('Speaker (' + rec.metadata.speaker_backend + ')', String(rec.metadata.speaker_similarity ?? 'N/A') + ' (min ' + rec.metadata.speaker_min_sim + ')');
    }}
    for (const [k, v] of Object.entries(rec.features || {{}})) addF(k, v);
    fCard.appendChild(fGrid);
    pane.appendChild(fCard);
  }}

  document.getElementById('searchInput').addEventListener('input', renderList);
  document.getElementById('sortSelect').addEventListener('change', renderList);
  fetchState().catch(err => {{
    document.getElementById('detailPane').textContent = String(err);
  }});
}})();
</script>
</body>
</html>
"""
    return html_doc.encode("utf-8")


class StudioHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        server_address: Tuple[str, int],
        context: StudioContext,
    ):
        self.context = context
        self.html_bytes = _render_studio_html(context.csrf_token)
        super().__init__(server_address, _StudioRequestHandler)
        bound_host, bound_port = self.server_address[:2]
        self.allowed_hosts = {
            f"{bound_host}:{bound_port}",
            f"127.0.0.1:{bound_port}",
            f"localhost:{bound_port}",
            f"[::1]:{bound_port}",
        }
        self.allowed_origins = {f"http://{h}" for h in self.allowed_hosts}


class _StudioRequestHandler(BaseHTTPRequestHandler):
    server: StudioHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress noisy per-range-chunk stderr logs by default
        return None

    def _send_security_headers(self, *, is_html: bool = False) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        if is_html:
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self' 'unsafe-inline'; "
                "style-src 'self' 'unsafe-inline'; media-src 'self' blob:; img-src 'self' data:;",
            )

    def _validate_host(self) -> bool:
        host = (self.headers.get("Host") or "").strip()
        if host not in self.server.allowed_hosts:
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"error": "Forbidden Host header."},
            )
            return False
        return True

    def _validate_post_csrf_and_origin(self) -> bool:
        origin = self.headers.get("Origin")
        if origin is not None and origin.strip() not in self.server.allowed_origins:
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"error": "Cross-origin POST rejected."},
            )
            return False
        sec_site = self.headers.get("Sec-Fetch-Site")
        if sec_site is not None and sec_site.strip().lower() not in ("same-origin", "none"):
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"error": "Cross-site POST rejected."},
            )
            return False
        token = (self.headers.get("X-PrismClean-Token") or "").strip()
        if not token or not hmac.compare_digest(token, self.server.context.csrf_token):
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"error": "Missing or invalid CSRF token."},
            )
            return False
        return True

    def _send_json(self, status: int, payload: Dict[str, Any], *, head_only: bool = False) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(int(status))
        self._send_security_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        if not head_only:
            self.wfile.write(raw)

    def _serve_audio_bytes(self, wav_bytes: bytes, *, head_only: bool = False) -> None:
        total = len(wav_bytes)
        range_hdr = self.headers.get("Range")
        if range_hdr:
            parsed = parse_byte_range(range_hdr, total)
            if parsed is None:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self._send_security_headers()
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes */{total}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            start, end = parsed
            chunk = wav_bytes[start : end + 1]
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self._send_security_headers()
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
            self.send_header("Content-Length", str(len(chunk)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if not head_only:
                self.wfile.write(chunk)
            return

        self.send_response(HTTPStatus.OK)
        self._send_security_headers()
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(total))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if not head_only:
            self.wfile.write(wav_bytes)

    def _serve_audio_file(self, filepath: str, *, head_only: bool = False) -> None:
        total = os.path.getsize(filepath)
        range_hdr = self.headers.get("Range")
        if range_hdr:
            parsed = parse_byte_range(range_hdr, total)
            if parsed is None:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self._send_security_headers()
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes */{total}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            start, end = parsed
            length = end - start + 1
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self._send_security_headers()
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if not head_only:
                with open(filepath, "rb") as f:
                    f.seek(start)
                    remaining = length
                    while remaining > 0:
                        buf = f.read(min(65536, remaining))
                        if not buf:
                            break
                        self.wfile.write(buf)
                        remaining -= len(buf)
            return

        self.send_response(HTTPStatus.OK)
        self._send_security_headers()
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(total))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if not head_only:
            with open(filepath, "rb") as f:
                while True:
                    buf = f.read(65536)
                    if not buf:
                        break
                    self.wfile.write(buf)

    def _handle_get_or_head(self, *, head_only: bool) -> None:
        if not self._validate_host():
            return
        parsed_url = urlparse(self.path)
        raw_path = parsed_url.path

        if raw_path in ("/", "/index.html"):
            body = self.server.html_bytes
            self.send_response(HTTPStatus.OK)
            self._send_security_headers(is_html=True)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if not head_only:
                self.wfile.write(body)
            return

        if raw_path == "/api/state":
            payload = self.server.context.build_state_payload()
            self._send_json(HTTPStatus.OK, payload, head_only=head_only)
            return

        if raw_path.startswith("/api/waveform/"):
            rec_id = unquote(raw_path[len("/api/waveform/") :])
            if "/" in rec_id or "\\" in rec_id or rec_id in ("", ".", ".."):
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Invalid record id."}, head_only=head_only)
                return
            status, payload = self.server.context.build_waveform_payload(rec_id)
            self._send_json(status, payload, head_only=head_only)
            return

        if raw_path.startswith("/api/audio/"):
            rest = raw_path[len("/api/audio/") :]
            parts = rest.split("/")
            if len(parts) != 2:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Invalid audio route."}, head_only=head_only)
                return
            rec_id = unquote(parts[0])
            kind = parts[1]
            if "/" in rec_id or "\\" in rec_id or rec_id in ("", ".", ".."):
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Invalid record id."}, head_only=head_only)
                return

            if kind == "after":
                status, fpath = self.server.context.resolve_after_audio_path(rec_id)
                if status == "not_found":
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown record id."}, head_only=head_only)
                    return
                if status == "disallowed":
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Artifact path outside run directory."}, head_only=head_only)
                    return
                if status != "ok" or fpath is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Exported audio unavailable."}, head_only=head_only)
                    return
                self._serve_audio_file(fpath, head_only=head_only)
                return

            if kind == "before":
                status, wav_bytes = self.server.context.get_before_wav_bytes(rec_id)
                if status == "not_found":
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown record id."}, head_only=head_only)
                    return
                if status in ("disallowed", "unauthorized_source"):
                    self._send_json(
                        HTTPStatus.FORBIDDEN,
                        {"error": "Source audio path disallowed or unauthorized (pass --source-root to authorize).", "before_status": status},
                        head_only=head_only,
                    )
                    return
                if status == "stale_source":
                    self._send_json(
                        HTTPStatus.CONFLICT,
                        {"error": "Original source file was modified since extraction.", "before_status": "stale_source"},
                        head_only=head_only,
                    )
                    return
                if status != "ok" or wav_bytes is None:
                    self._send_json(
                        HTTPStatus.NOT_FOUND,
                        {"error": "Original source audio unavailable.", "before_status": status},
                        head_only=head_only,
                    )
                    return
                self._serve_audio_bytes(wav_bytes, head_only=head_only)
                return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."}, head_only=head_only)

    def do_GET(self) -> None:
        self._handle_get_or_head(head_only=False)

    def do_HEAD(self) -> None:
        self._handle_get_or_head(head_only=True)

    def do_POST(self) -> None:
        if not self._validate_host():
            return
        if not self._validate_post_csrf_and_origin():
            return

        parsed_url = urlparse(self.path)
        if parsed_url.path != "/api/review":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})
            return

        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length."})
            return
        if length <= 0 or length > 65536:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body length."})
            return

        raw_body = self.rfile.read(length)
        try:
            body = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Malformed JSON body."})
            return

        if not isinstance(body, dict):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON body must be an object."})
            return

        rec_id = body.get("record_id")
        decision = body.get("decision")
        note = body.get("note", "")
        expected_rev = body.get("expected_revision")
        if not isinstance(rec_id, str) or not rec_id:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing record_id."})
            return
        if expected_rev is not None and (isinstance(expected_rev, bool) or not isinstance(expected_rev, int)):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "expected_revision must be an integer."})
            return

        try:
            new_state = self.server.context.review_store.update(
                rec_id,
                decision,
                note=note if isinstance(note, str) else "",
                expected_revision=expected_rev,
            )
        except KeyError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            return
        except ReviewConflictError as exc:
            self._send_json(
                HTTPStatus.CONFLICT,
                {
                    "error": str(exc),
                    "expected_revision": exc.expected_revision,
                    "current_revision": exc.current_revision,
                },
            )
            return
        except (ValueError, Exception) as exc:
            status_code = HTTPStatus.CONFLICT if "stale manifest" in str(exc).lower() else HTTPStatus.BAD_REQUEST
            self._send_json(status_code, {"error": str(exc)})
            return

        self._send_json(
            HTTPStatus.OK,
            {
                "ok": True,
                "revision": new_state["revision"],
                "override_count": len(new_state["overrides"]),
            },
        )


def create_studio_server(
    run_dir: str,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    allowed_source_roots: Optional[Sequence[str]] = None,
    decode_cache_bytes: int = 64 * 1024 * 1024,
) -> StudioHTTPServer:
    """Create a configured PrismClean Studio HTTP server bound to host:port."""
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(
            f"PrismClean Studio is strictly local loopback-only (got host={host!r}). "
            "Use 127.0.0.1, localhost, or ::1."
        )
    if isinstance(port, bool) or not isinstance(port, int) or not (0 <= port <= 65535):
        raise ValueError(f"port must be an integer in [0, 65535], got {port!r}")

    ctx = StudioContext(
        run_dir,
        allowed_source_roots=allowed_source_roots,
        decode_cache_bytes=decode_cache_bytes,
    )
    return StudioHTTPServer((host, port), ctx)


def run_studio(
    run_dir: str,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    allowed_source_roots: Optional[Sequence[str]] = None,
) -> None:
    server = create_studio_server(
        run_dir,
        host=host,
        port=port,
        allowed_source_roots=allowed_source_roots,
    )
    bound_host, bound_port = server.server_address[:2]
    print(f"=== PrismClean Studio ===")
    print(f"Run Dir : {server.context.run_dir}")
    print(f"URL     : http://{bound_host}:{bound_port}/")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping PrismClean Studio...")
    finally:
        server.server_close()
