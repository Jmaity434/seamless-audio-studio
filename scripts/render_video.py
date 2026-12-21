#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified Long-Form Video & Beat-Reactive Audio Spectrum Renderer (16:9 / 9:16, 24/30/60 FPS)
--------------------------------------------------------------------------------------------
Visual modes:
  1) ambient         : Ultra-fast periodic devotional loop (calm Ken Burns zoom breath, subtle
                       multi-photo crossfade if 2+ photos supplied, soft warm aura & drifting motes),
                       stream-copied cleanly to any full audio duration (30m - 2h+ in minutes).
  2) scenic-spectrum : Full-frame sharp artwork + 20-150 Hz subtle bass optical zoom pulse,
                       bass-accelerated golden embers, and a 78%-smoothed 40-4000 Hz glowing symmetric
                       audio spectrum blended transparently over bottom-center/left/right horizon.
  3) circle-spectrum : Darkened/blurred bass-shaking background + circular-cropped center thumbnail
                       pulsing 100%-112% on beats + glowing 360-deg circular 40-4000 Hz audio spectrum
                       ring matched to dominant artwork colors + reactive embers.
"""

import argparse
import concurrent.futures
import math
import os
import subprocess
import tempfile
import time

import cv2
import numpy as np
from PIL import Image


def probe_duration(media_path):
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", media_path
    ]
    return float(subprocess.check_output(cmd, text=True).strip())


def detect_hw_encoder():
    """Return best working H.264 encoder for fast single-stream rendering, or libx264."""
    res = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True)
    enc_list = res.stdout
    for cand in ("h264_nvenc", "h264_videotoolbox", "h264_amf", "h264_qsv"):
        if cand in enc_list:
            test = subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=128x128:r=24",
                    "-t", "0.1", "-c:v", cand, "-pix_fmt", "yuv420p", "-f", "null", "-"
                ],
                capture_output=True
            )
            if test.returncode == 0:
                return cand
    return "libx264"


def fit_cover_lanczos(img_path, target_w, target_h, fit_mode="cover"):
    """Load RGB image via Pillow (Unicode-safe) and resize cleanly without stretching."""
    with Image.open(img_path) as im:
        im_rgb = im.convert("RGB")
        iw, ih = im_rgb.size
        src_ar = iw / max(1, ih)
        dst_ar = target_w / max(1, target_h)

        if fit_mode == "contain-blur" and abs(src_ar - dst_ar) > 0.25:
            # Blurred darkened background canvas + sharp uncropped centered foreground
            bg_scale = max(target_w / iw, target_h / ih)
            bw, bh = int(round(iw * bg_scale)), int(round(ih * bg_scale))
            bg = im_rgb.resize((bw, bh), Image.Resampling.LANCZOS)
            x0, y0 = (bw - target_w) // 2, (bh - target_h) // 2
            bg_crop = cv2.cvtColor(np.asarray(bg.crop((x0, y0, x0 + target_w, y0 + target_h))), cv2.COLOR_RGB2BGR)
            bg_blur = (cv2.GaussianBlur(bg_crop, (0, 0), sigmaX=28, sigmaY=28).astype(np.float32) * 0.48).astype(np.uint8)

            fg_scale = min((target_w * 0.94) / iw, (target_h * 0.94) / ih)
            fw, fh = int(round(iw * fg_scale)), int(round(ih * fg_scale))
            fg_bgr = cv2.cvtColor(np.asarray(im_rgb.resize((fw, fh), Image.Resampling.LANCZOS)), cv2.COLOR_RGB2BGR)
            fx, fy = (target_w - fw) // 2, (target_h - fh) // 2
            bg_blur[fy:fy + fh, fx:fx + fw] = fg_bgr
            return bg_blur

        # Cover crop centered cleanly
        scale = max(target_w / iw, target_h / ih)
        rw, rh = int(round(iw * scale)), int(round(ih * scale))
        im_res = im_rgb.resize((rw, rh), Image.Resampling.LANCZOS)
        x0 = max(0, (rw - target_w) // 2)
        y0 = max(0, (rh - target_h) // 2)
        cropped = im_res.crop((x0, y0, x0 + target_w, y0 + target_h))
        return cv2.cvtColor(np.asarray(cropped), cv2.COLOR_RGB2BGR)


def extract_dominant_palette(img_bgr):
    small = cv2.resize(img_bgr, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    hsv = cv2.cvtColor(small.astype(np.uint8), cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)
    weights = (sat / 255.0 + 0.15) * (val / 255.0)
    mask = val > 60
    if np.any(mask):
        w = weights[mask][:, None]
        dom_bgr = np.sum(small[mask] * w, axis=0) / np.maximum(np.sum(w), 1e-6)
    else:
        dom_bgr = np.array([70.0, 185.0, 255.0], dtype=np.float32)
    dom_bgr = np.clip(dom_bgr * 1.15 + np.array([15.0, 45.0, 65.0]), 0, 255).astype(np.uint8)
    core_bgr = np.clip(0.55 * np.array([220.0, 246.0, 255.0]) + 0.45 * dom_bgr, 0, 255).astype(np.uint8)
    return dom_bgr, core_bgr


def analyze_audio_reactive(audio_path, fps, n_bars=64, sr=22050, smooth_factor=0.78):
    t0 = time.time()
    dur = probe_duration(audio_path)
    n_frames = max(2, int(round(dur * fps)))

    cmd = ["ffmpeg", "-v", "error", "-i", audio_path, "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1"]
    pcm_bytes = subprocess.check_output(cmd)
    y = np.frombuffer(pcm_bytes, dtype=np.float32)
    if len(y) == 0:
        raise RuntimeError(f"Empty audio stream from {audio_path}")

    n_fft = 2048
    half_fft = n_fft // 2
    y_pad = np.pad(y, (half_fft, half_fft), mode="constant")
    win = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    bass_mask = (freqs >= 20.0) & (freqs <= 150.0)
    f_edges = np.geomspace(40.0, 4000.0, n_bars + 1)
    f_centers = np.sqrt(f_edges[:-1] * f_edges[1:])
    tilt = ((f_centers / 260.0) ** 0.30).astype(np.float32)

    n_bins = len(freqs)
    band_mat = np.zeros((n_bins, n_bars), dtype=np.float32)
    for b in range(n_bars):
        fc = f_centers[b]
        fl, fh = f_edges[b], f_edges[b + 1]
        in_band = (freqs >= fl) & (freqs <= fh)
        if np.any(in_band):
            band_mat[in_band, b] = 1.0 / np.sum(in_band)
        else:
            idx_hi = min(n_bins - 1, int(np.searchsorted(freqs, fc)))
            idx_lo = max(0, idx_hi - 1)
            if idx_hi == idx_lo:
                band_mat[idx_lo, b] = 1.0
            else:
                alpha = (fc - freqs[idx_lo]) / max(freqs[idx_hi] - freqs[idx_lo], 1e-6)
                band_mat[idx_lo, b] = 1.0 - alpha
                band_mat[idx_hi, b] = alpha

    bass_raw = np.zeros(n_frames, dtype=np.float32)
    spec_raw = np.zeros((n_frames, n_bars), dtype=np.float32)
    chunk = 2048
    offsets = np.arange(n_fft, dtype=np.int64)[None, :]
    for s in range(0, n_frames, chunk):
        e = min(n_frames, s + chunk)
        idx = np.arange(s, e, dtype=np.float64)
        centers = np.clip(np.round(idx * sr / fps).astype(np.int64), 0, len(y) - 1)
        frames = y_pad[centers[:, None] + offsets] * win[None, :]
        mag = np.abs(np.fft.rfft(frames, axis=1)).astype(np.float32) / (n_fft * 0.5)
        bass_raw[s:e] = np.sqrt(np.mean(mag[:, bass_mask] ** 2, axis=1))
        spec_raw[s:e] = np.dot(mag, band_mat)

    pos_b = bass_raw[bass_raw > np.percentile(bass_raw, 10)]
    b_scale = float(np.percentile(pos_b, 97)) if len(pos_b) else 1.0
    if b_scale <= 1e-7:
        b_scale = float(np.max(bass_raw)) or 1.0
    bass_norm = np.clip((bass_raw / max(b_scale, 1e-6)) ** 0.78, 0.0, 1.15)

    active_mask = bass_raw > (0.08 * b_scale)
    s_ref = spec_raw[active_mask] if np.any(active_mask) else spec_raw
    s_scale = float(np.percentile(s_ref * tilt[None, :], 98.5)) or 1.0
    spec_norm = np.clip(((spec_raw * tilt[None, :]) / max(s_scale, 1e-6)) ** 0.62, 0.0, 1.05)

    alpha_spec = float(smooth_factor ** (60.0 / fps))
    alpha_att = float(0.45 ** (60.0 / fps))
    alpha_rel = float(0.89 ** (60.0 / fps))
    hit_decay = float(0.84 ** (60.0 / fps))
    slow_alpha = float(0.95 ** (60.0 / fps))

    bass_env = np.zeros(n_frames, dtype=np.float32)
    bass_hit = np.zeros(n_frames, dtype=np.float32)
    spec_smooth = np.zeros_like(spec_norm)
    prev_b, slow_b, prev_hit = 0.0, 0.0, 0.0
    prev_s = np.zeros(n_bars, dtype=np.float32)

    for i in range(n_frames):
        bn = float(bass_norm[i])
        prev_b = (alpha_att if bn > prev_b else alpha_rel) * prev_b + (1.0 - (alpha_att if bn > prev_b else alpha_rel)) * bn
        slow_b = slow_alpha * slow_b + (1.0 - slow_alpha) * prev_b
        prev_hit = max(max(0.0, (prev_b - slow_b) * 2.8), prev_hit * hit_decay)
        bass_env[i] = min(1.0, prev_b)
        bass_hit[i] = min(1.0, prev_hit)
        prev_s = alpha_spec * prev_s + (1.0 - alpha_spec) * spec_norm[i]
        spec_smooth[i] = np.clip(prev_s, 0.0, 1.0)

    k = np.array([0.16, 0.68, 0.16], dtype=np.float32)
    sp = np.pad(spec_smooth, ((0, 0), (1, 1)), mode="edge")
    spec_smooth = k[0] * sp[:, :-2] + k[1] * sp[:, 1:-1] + k[2] * sp[:, 2:]
    print(f"Audio analyzed in {time.time() - t0:.2f}s | dur={dur:.2f}s | frames={n_frames} @ {fps}fps", flush=True)
    return {"duration": dur, "n_frames": n_frames, "fps": fps, "bass_env": bass_env, "bass_hit": bass_hit, "spec": spec_smooth}


def make_vignette_u8(w, h, strength=0.08):
    gw, gh = max(64, w // 4), max(64, h // 4)
    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
    nx = (xx / gw - 0.5) * 2.0
    ny = (yy / gh - 0.5) * 2.0
    mask = 1.0 - strength * np.clip(((nx * nx + ny * ny) - 0.45) / 1.4, 0.0, 1.0)
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
    m_u8 = np.clip(np.round(mask * 255.0), 0, 255).astype(np.uint8)
    return np.repeat(m_u8[:, :, None], 3, axis=2)


def make_radial_glow_u8(w, h, cx_rel, cy_rel, rx_rel, ry_rel, bgr_col, intensity=1.0):
    gw, gh = max(64, w // 2), max(64, h // 2)
    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
    dx = (xx / gw - cx_rel) / rx_rel
    dy = (yy / gh - cy_rel) / ry_rel
    falloff = np.exp(-2.2 * (dx * dx + dy * dy)) * intensity
    layer = falloff[:, :, None] * np.array(bgr_col, dtype=np.float32)[None, None, :]
    return np.clip(cv2.resize(layer, (w, h), interpolation=cv2.INTER_LINEAR) * 255.0, 0, 255).astype(np.uint8)


def screen_u8(base_u8, glow_u8):
    return np.clip(
        base_u8.astype(np.uint16) + ((255 - base_u8.astype(np.uint16)) * glow_u8.astype(np.uint16)) // 255,
        0, 255
    ).astype(np.uint8)


def create_ember_sprites():
    sprites = {}
    for rad in range(3, 9):
        sz = rad * 4 + 1
        c = sz // 2
        yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
        d2 = ((xx - c) ** 2 + (yy - c) ** 2) / max(1.0, (rad * 0.85) ** 2)
        core = np.exp(-2.4 * d2)
        halo = 0.55 * np.exp(-0.65 * d2)
        alpha = np.clip(core + halo, 0.0, 1.0)
        bgr = np.zeros((sz, sz, 3), dtype=np.float32)
        bgr[:, :, 0] = 0.45 * halo + 0.90 * core
        bgr[:, :, 1] = 0.78 * halo + 0.96 * core
        bgr[:, :, 2] = 1.00 * (halo + core)
        sprites[rad] = (np.clip(bgr * alpha[:, :, None] * 255.0, 0, 255).astype(np.uint8), sz)
    return sprites


def build_enc_flags(encoder, preset="superfast", crf=19):
    if encoder == "h264_nvenc":
        return ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", str(crf)]
    if encoder == "h264_amf":
        return ["-c:v", "h264_amf", "-usage", "ultralowlatency", "-quality", "speed", "-rc", "cqp", "-qp_i", str(crf), "-qp_p", str(crf + 1)]
    if encoder == "h264_qsv":
        return ["-c:v", "h264_qsv", "-preset", "fast", "-global_quality", str(crf)]
    if encoder == "h264_videotoolbox":
        return ["-c:v", "h264_videotoolbox", "-q:v", "65"]
    return ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-threads", "4"]


def render_ambient_mode(args, w, h, encoder):
    """Fast periodic devotional cycle (supports 1+ photos with slow Ken Burns + crossfades) -> fast stream copy."""
    t0 = time.time()
    dur = probe_duration(args.audio) if args.max_sec is None else min(probe_duration(args.audio), args.max_sec)
    n_img = len(args.image)
    cycle_sec = min(dur, float(max(30, min(180, 30 * n_img)) if n_img > 1 else 60.0))
    n_frames = max(2, int(round(cycle_sec * args.fps)))

    up_w, up_h = int(round(w * 1.06)), int(round(h * 1.06))
    bases = [fit_cover_lanczos(p, up_w, up_h, fit_mode=args.fit) for p in args.image]
    vig_u8 = make_vignette_u8(w, h, strength=0.08)
    glow_layer = make_radial_glow_u8(w, h, 0.50, 0.36, 0.34, 0.32, (0.58, 0.85, 1.0), intensity=0.05)

    rng = np.random.default_rng(2026)
    n_p = 44
    gw, gh = w // 2, h // 2
    p_x0 = rng.uniform(0, gw, size=n_p)
    p_y0 = rng.uniform(0, gh, size=n_p)
    p_wraps = rng.choice([1, 2], size=n_p, p=[0.7, 0.3])
    p_xamp = rng.uniform(8, 22, size=n_p)
    p_xf = rng.choice([1, 2, 3], size=n_p)
    p_xp = rng.uniform(0, 2 * math.pi, size=n_p)
    p_rad = rng.uniform(1.8, 4.4, size=n_p)
    p_ab = rng.uniform(0.18, 0.44, size=n_p)
    p_af = rng.choice([2, 3, 4], size=n_p)
    p_ap = rng.uniform(0, 2 * math.pi, size=n_p)

    with tempfile.TemporaryDirectory(prefix="amb_vis_") as tmpdir:
        cycle_mp4 = os.path.join(tmpdir, "cycle.mp4")
        vflags = build_enc_flags(encoder, preset=args.preset, crf=19)
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{w}x{h}", "-pix_fmt", "bgr24", "-r", str(args.fps),
            "-i", "pipe:0", *vflags, "-pix_fmt", "yuv420p", "-g", str(args.fps * 2), cycle_mp4
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        scale_base = w / up_w
        cx_s, cy_s = up_w * 0.50, up_h * 0.49
        cx_d, cy_d = w * 0.50, h * 0.49
        xfade_frames = int(round(2.0 * args.fps)) if n_img > 1 else 0
        seg_len = n_frames / n_img

        canvas_p = np.zeros((gh, gw, 3), dtype=np.float32)
        motes_u8 = np.empty((h, w, 3), dtype=np.uint8)
        frame = np.empty((h, w, 3), dtype=np.uint8)

        for fi in range(n_frames):
            u = fi / n_frames
            zoom = 1.012 - 0.012 * math.cos(2.0 * math.pi * u)
            eff = scale_base * zoom
            M = np.array([[eff, 0.0, cx_d - eff * cx_s], [0.0, eff, cy_d - eff * cy_s]], dtype=np.float32)

            idx_a = int(fi // seg_len) % n_img
            cv2.warpAffine(bases[idx_a], M, (w, h), dst=frame, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            if xfade_frames > 0:
                pos_in_seg = fi - idx_a * seg_len
                if pos_in_seg > seg_len - xfade_frames:
                    alpha = float((pos_in_seg - (seg_len - xfade_frames)) / xfade_frames)
                    idx_b = (idx_a + 1) % n_img
                    fb = cv2.warpAffine(bases[idx_b], M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                    cv2.addWeighted(frame, 1.0 - alpha, fb, alpha, 0, dst=frame)

            canvas_p.fill(0.0)
            xs = (p_x0 + p_xamp * np.sin(2.0 * math.pi * p_xf * u + p_xp)) % gw
            ys = (p_y0 - p_wraps * gh * u) % gh
            als = p_ab * (0.55 + 0.45 * np.sin(2.0 * math.pi * p_af * u + p_ap))
            for k in range(n_p):
                cv2.circle(canvas_p, (int(round(xs[k])), int(round(ys[k]))), max(1, int(round(p_rad[k]))),
                           (float(als[k]) * 0.58, float(als[k]) * 0.85, float(als[k])), -1, lineType=cv2.LINE_AA)
            cv2.GaussianBlur(canvas_p, (0, 0), sigmaX=2.6, sigmaY=2.6, dst=canvas_p)
            cv2.resize(np.clip(canvas_p * 110.0, 0, 120).astype(np.uint8), (w, h), dst=motes_u8, interpolation=cv2.INTER_LINEAR)
            aura_mod = (glow_layer.astype(np.float32) * (0.7 + 0.4 * math.sin(2.0 * math.pi * 2.0 * u))).astype(np.uint8)
            cv2.add(motes_u8, aura_mod, dst=motes_u8)

            frame[:] = screen_u8(frame, motes_u8)
            cv2.multiply(frame, vig_u8, dst=frame, scale=1.0 / 255.0)
            proc.stdin.write(frame)

        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(proc.stderr.read().decode("utf-8", errors="ignore"))

        audio_ext = os.path.splitext(args.audio)[1].lower()
        acodec = ["-c:a", "copy"] if audio_ext in (".m4a", ".aac", ".mp4") else ["-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-ac", "2"]
        subprocess.run([
            "ffmpeg", "-y", "-v", "error", "-stream_loop", "-1", "-i", cycle_mp4, "-i", args.audio,
            "-t", f"{dur:.3f}", "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", *acodec,
            "-shortest", "-movflags", "+faststart", args.output
        ], check=True)
    print(f"DONE (ambient): {args.output} in {time.time() - t0:.1f}s", flush=True)


class ScenicSpectrumRenderer:
    def __init__(self, img_path, w=1920, h=1080, fps=30, n_zoom=96, bass_hit_arr=None, fit_mode="cover", spec_pos="bottom-center"):
        self.w, self.h, self.fps = w, h, fps
        up_w, up_h = int(round(w * 1.05)), int(round(h * 1.05))
        base_bgr = fit_cover_lanczos(img_path, up_w, up_h, fit_mode=fit_mode)
        self.dom_bgr, _ = extract_dominant_palette(base_bgr)

        # Target U/V palette shift cleanly matched to artwork (4x4 block gives separate U row 4 & V row 5 in I420)
        patch_4x4 = np.broadcast_to(self.dom_bgr, (4, 4, 3)).copy()
        dom_yuv = cv2.cvtColor(patch_4x4, cv2.COLOR_BGR2YUV_I420)
        self.target_u = int(dom_yuv[4, 0])
        self.target_v = int(dom_yuv[5, 0])

        vig = make_vignette_u8(w, h, strength=0.07)
        glow_a = make_radial_glow_u8(w, h, 0.50, 0.38, 0.35, 0.30, self.dom_bgr.astype(np.float32) / 255.0, intensity=0.05)

        scale_base = w / up_w
        cx_s, cy_s = up_w * 0.50, up_h * 0.49
        cx_d, cy_d = w * 0.50, h * 0.49
        self.zoom_cache_yuv = []
        self.n_zoom = n_zoom
        tmp = np.empty((h, w, 3), dtype=np.uint8)
        for k in range(n_zoom):
            zoom = 1.0 + 0.023 * (k / max(1, n_zoom - 1))
            eff = scale_base * zoom
            M = np.array([[eff, 0.0, cx_d - eff * cx_s], [0.0, eff, cy_d - eff * cy_s]], dtype=np.float32)
            cv2.warpAffine(base_bgr, M, (w, h), dst=tmp, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            blended = screen_u8(tmp, glow_a)
            cv2.multiply(blended, vig, dst=blended, scale=1.0 / 255.0)
            self.zoom_cache_yuv.append(cv2.cvtColor(blended, cv2.COLOR_BGR2YUV_I420))

        # Vectorized spectrum strip alignment (even coords for YUV420p)
        if w >= h:
            self.rw, self.rh = 760, 188
            self.ry0 = 864
            if spec_pos == "bottom-left":
                self.rx0 = 64
            elif spec_pos == "bottom-right":
                self.rx0 = w - self.rw - 64
            else:
                self.rx0 = ((w - self.rw) // 2) & ~1
            self.y_mid, self.max_bar_h, self.n_vis_bars = 112, 82, 68
        else:
            self.rx0, self.ry0 = 60, int(h * 0.72) & ~1
            self.rw, self.rh = (w - 120) & ~1, 260
            self.y_mid, self.max_bar_h, self.n_vis_bars = 152, 122, 64

        x_start = 24
        step = (self.rw - 48) / self.n_vis_bars
        bar_w = max(3, int(round(step * 0.48)))
        self.col_bar_idx = np.zeros(self.rw, dtype=np.int32)
        col_weight = np.zeros(self.rw, dtype=np.float32)
        for bi in range(self.n_vis_bars):
            bx1 = int(round(x_start + bi * step))
            bx2 = min(self.rw - 24, bx1 + bar_w)
            bw_act = max(1, bx2 - bx1)
            self.col_bar_idx[bx1:bx2] = bi
            col_weight[bx1:bx2] = np.sin(np.linspace(0.22 * math.pi, 0.78 * math.pi, bw_act, dtype=np.float32))
        self.col_valid = (col_weight > 0.0)[None, :]
        self.col_w_u8 = np.broadcast_to(np.round(col_weight * 250.0).astype(np.uint8)[None, :], (self.rh, self.rw)).copy()
        self.col_ref_u8 = np.broadcast_to(np.round(col_weight * 105.0).astype(np.uint8)[None, :], (self.rh, self.rw)).copy()
        self.yy = np.arange(self.rh, dtype=np.int32)[:, None]
        self.spec_lum = np.zeros((self.rh, self.rw), dtype=np.uint8)
        self.spec_glow_y = np.zeros((self.rh, self.rw), dtype=np.uint8)
        self.horizon_y = np.zeros((self.rh, self.rw), dtype=np.uint8)
        cx_l = np.linspace(-1.0, 1.0, self.rw, dtype=np.float32)
        line_fade = np.clip(1.0 - cx_l ** 2, 0.0, 1.0) ** 1.4
        for dy, mult in ((-1, 0.45), (0, 0.95), (1, 0.45)):
            self.horizon_y[self.y_mid + dy, :] = np.clip(215 * line_fade * mult, 0, 255).astype(np.uint8)

        ex = np.linspace(-1.0, 1.0, self.rw, dtype=np.float32)
        ey = np.linspace(-1.0, 1.0, self.rh, dtype=np.float32)
        wx = np.clip(1.0 - np.maximum(0.0, np.abs(ex) - 0.85) / 0.15, 0.0, 1.0)
        wy = np.clip(1.0 - np.maximum(0.0, np.abs(ey) - 0.82) / 0.18, 0.0, 1.0)
        self.roi_fade_u8 = np.round((wy[:, None] * wx[None, :]) * 255.0).astype(np.uint8)

        rng = np.random.default_rng(2026)
        n_p = 38
        self.p_x0 = rng.uniform(24.0, w - 24.0, size=n_p).astype(np.float32)
        self.p_y0 = rng.uniform(24.0, h - 24.0, size=n_p).astype(np.float32)
        self.p_vy = rng.uniform(16.0, 42.0, size=n_p).astype(np.float32)
        self.p_xf = rng.choice([0.08, 0.12, 0.18], size=n_p).astype(np.float32)
        self.p_xa = rng.uniform(10.0, 26.0, size=n_p).astype(np.float32)
        self.p_xp = rng.uniform(0.0, 2.0 * math.pi, size=n_p).astype(np.float32)
        self.p_rad = rng.integers(3, 8, size=n_p)
        self.p_ab = rng.uniform(0.28, 0.62, size=n_p).astype(np.float32)
        self.sprites = create_ember_sprites()
        self.ember_clock = np.cumsum((1.0 + 1.55 * bass_hit_arr.astype(np.float64)) / fps).astype(np.float32) if bass_hit_arr is not None else None

        half_n = self.n_vis_bars // 2
        idx_norm = np.linspace(0.0, 1.0, half_n, dtype=np.float32)
        taper_half = (0.35 + 0.65 * np.cos(0.42 * math.pi * idx_norm)) * (1.0 - 0.12 * idx_norm)
        self.sym_taper = np.concatenate([taper_half[::-1], taper_half]).astype(np.float32)
        src_idx = np.round(np.linspace(0, 63, half_n)).astype(np.int32)
        self.sym_map = np.concatenate([src_idx[::-1], src_idx])

    def render_frame_yuv(self, fi, bass_env, bass_hit, spec_64, out_yuv=None):
        t = fi / self.fps
        breath = 0.5 - 0.5 * math.cos(2.0 * math.pi * t / 48.0)
        z_amt = min(1.0, max(0.0, 0.24 * breath + 0.52 * bass_env + 0.34 * bass_hit))
        z_idx = int(round(z_amt * (self.n_zoom - 1)))

        if out_yuv is None:
            buf = self.zoom_cache_yuv[z_idx].copy()
        else:
            np.copyto(out_yuv, self.zoom_cache_yuv[z_idx])
            buf = out_yuv

        h, w = self.h, self.w
        y_plane = buf[:h, :]
        u_plane = buf[h:h + h // 4, :].reshape(h // 2, w // 2)
        v_plane = buf[h + h // 4:, :].reshape(h // 2, w // 2)

        t_p = float(self.ember_clock[fi]) if self.ember_clock is not None else t
        gain_p = 0.72 + 0.55 * bass_hit + 0.25 * bass_env
        for k in range(len(self.p_x0)):
            px = int((self.p_x0[k] + self.p_xa[k] * math.sin(2.0 * math.pi * self.p_xf[k] * t + self.p_xp[k])) % w)
            py = int((self.p_y0[k] - self.p_vy[k] * t_p) % h)
            spr, sz = self.sprites[int(self.p_rad[k])]
            x1, y1 = px - sz // 2, py - sz // 2
            if 0 <= x1 and x1 + sz <= w and 0 <= y1 and y1 + sz <= h:
                a = min(1.0, float(self.p_ab[k]) * gain_p)
                add_y = ((spr[:, :, 2].astype(np.uint16) * int(a * 190)) >> 8).astype(np.uint8)
                cv2.add(y_plane[y1:y1 + sz, x1:x1 + sz], add_y, dst=y_plane[y1:y1 + sz, x1:x1 + sz])

        vals = spec_64[self.sym_map] * self.sym_taper
        bh_bars = np.maximum(2, np.round(vals * self.max_bar_h).astype(np.int32))
        col_h = bh_bars[self.col_bar_idx]
        y_top = (self.y_mid - col_h)[None, :]
        y_bot = (self.y_mid + (col_h * 42 // 100))[None, :]

        up_mask = (self.yy >= y_top) & (self.yy <= self.y_mid) & self.col_valid
        dn_mask = (self.yy >= self.y_mid + 2) & (self.yy <= y_bot) & self.col_valid
        self.spec_lum.fill(0)
        np.copyto(self.spec_lum, self.col_w_u8, where=up_mask)
        np.copyto(self.spec_lum, self.col_ref_u8, where=dn_mask)

        cv2.GaussianBlur(self.spec_lum, (0, 0), sigmaX=5.0, sigmaY=4.0, dst=self.spec_glow_y)
        cv2.add(self.spec_glow_y, self.horizon_y, dst=self.spec_glow_y)
        cv2.addWeighted(self.spec_lum, 0.85, self.spec_glow_y, 0.95, 0, dst=self.spec_lum)
        cv2.multiply(self.spec_lum, self.roi_fade_u8, dst=self.spec_lum, scale=1.0 / 255.0)

        y_dst = y_plane[self.ry0:self.ry0 + self.rh, self.rx0:self.rx0 + self.rw]
        sy_add = ((255 - y_dst.astype(np.uint16)) * self.spec_lum.astype(np.uint16) // 255).astype(np.uint8)
        cv2.add(y_dst, sy_add, dst=y_dst)

        hy0, hx0 = self.ry0 // 2, self.rx0 // 2
        hrh, hrw = self.rh // 2, self.rw // 2
        lum_half = self.spec_lum[::2, ::2]
        if np.any(lum_half > 4):
            a_i16 = np.clip(lum_half.astype(np.int16) - 4, 0, 180)
            u_dst = u_plane[hy0:hy0 + hrh, hx0:hx0 + hrw]
            v_dst = v_plane[hy0:hy0 + hrh, hx0:hx0 + hrw]
            u_dst[:] = np.clip(u_dst.astype(np.int16) + ((self.target_u - u_dst.astype(np.int16)) * a_i16) // 255, 0, 255).astype(np.uint8)
            v_dst[:] = np.clip(v_dst.astype(np.int16) + ((self.target_v - v_dst.astype(np.int16)) * a_i16) // 255, 0, 255).astype(np.uint8)
        return buf


class CircleSpectrumRenderer:
    def __init__(self, img_path, w=1920, h=1080, fps=30, bass_hit_arr=None):
        self.w, self.h, self.fps = w, h, fps
        with Image.open(img_path) as im:
            base_bgr = cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2BGR)
        self.dom_bgr, self.core_bgr = extract_dominant_palette(base_bgr)

        ih, iw = base_bgr.shape[:2]
        sc = max(w * 1.12 / iw, h * 1.12 / ih)
        bg_scaled = cv2.resize(base_bgr, (int(round(iw * sc)), int(round(ih * sc))), interpolation=cv2.INTER_AREA)
        self.bg_dark = (cv2.GaussianBlur(bg_scaled, (0, 0), sigmaX=24, sigmaY=24).astype(np.float32) * 0.42).astype(np.uint8)
        self.vig = make_vignette_u8(w, h, strength=0.35)

        side = min(iw, ih)
        x1 = max(0, (iw - side) // 2)
        y1 = max(0, (ih - side) // 2)
        self.disc_src = base_bgr[y1:y1 + side, x1:x1 + side].copy()
        self.base_radius = int(min(w, h) * 0.19)

        rng = np.random.default_rng(2026)
        n_p = 54
        self.p_x0 = rng.uniform(0, w, size=n_p).astype(np.float32)
        self.p_y0 = rng.uniform(0, h, size=n_p).astype(np.float32)
        self.p_vy = rng.uniform(22.0, 56.0, size=n_p).astype(np.float32)
        self.p_rad = rng.integers(3, 8, size=n_p)
        self.sprites = create_ember_sprites()
        self.ember_clock = np.cumsum((1.0 + 1.8 * bass_hit_arr.astype(np.float64)) / fps).astype(np.float32) if bass_hit_arr is not None else None

    def render_frame_yuv(self, fi, bass_env, bass_hit, spec_64, out_yuv=None):
        t = fi / self.fps
        zoom = 1.0 + 0.045 * bass_env + 0.025 * bass_hit
        dx, dy = 5.5 * bass_hit * math.sin(t * 21.0), 4.5 * bass_hit * math.cos(t * 17.0)
        bh, bw = self.bg_dark.shape[:2]
        M = np.array([
            [zoom, 0.0, self.w * 0.5 - (bw * 0.5) * zoom + dx],
            [0.0, zoom, self.h * 0.5 - (bh * 0.5) * zoom + dy]
        ], dtype=np.float32)
        frame = cv2.warpAffine(self.bg_dark, M, (self.w, self.h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        cv2.multiply(frame, self.vig, dst=frame, scale=1.0 / 255.0)

        t_p = float(self.ember_clock[fi]) if self.ember_clock is not None else t
        for k in range(len(self.p_x0)):
            px = int((self.p_x0[k] + 18.0 * math.sin(t + k)) % self.w)
            py = int((self.p_y0[k] - self.p_vy[k] * t_p) % self.h)
            spr, sz = self.sprites[int(self.p_rad[k])]
            x1, y1 = px - sz // 2, py - sz // 2
            if 0 <= x1 and x1 + sz <= self.w and 0 <= y1 and y1 + sz <= self.h:
                cv2.add(frame[y1:y1 + sz, x1:x1 + sz], spr, dst=frame[y1:y1 + sz, x1:x1 + sz])

        cx, cy = self.w // 2, self.h // 2
        pulse_scale = 1.0 + 0.12 * min(1.0, 0.65 * bass_env + 0.50 * bass_hit)
        r_curr = int(round(self.base_radius * pulse_scale))

        ring_box = r_curr + 190
        rx1, ry1 = max(0, cx - ring_box), max(0, cy - ring_box)
        rx2, ry2 = min(self.w, cx + ring_box), min(self.h, cy + ring_box)
        lcx, lcy = cx - rx1, cy - ry1
        spec_canv = np.zeros((ry2 - ry1, rx2 - rx1, 3), dtype=np.uint8)

        vals = np.concatenate([spec_64, spec_64[::-1]])
        n_rays = len(vals)
        dom_c = tuple(int(c) for c in self.dom_bgr)
        core_c = tuple(int(c) for c in self.core_bgr)
        cv2.circle(spec_canv, (lcx, lcy), r_curr + 2, dom_c, 3, lineType=cv2.LINE_AA)
        for ri in range(n_rays):
            ang = -math.pi * 0.5 + 2.0 * math.pi * (ri / n_rays)
            ca, sa = math.cos(ang), math.sin(ang)
            bar_len = 8.0 + float(vals[ri]) * 125.0
            p1 = (int(round(lcx + (r_curr + 3) * ca)), int(round(lcy + (r_curr + 3) * sa)))
            p2 = (int(round(lcx + (r_curr + 3 + bar_len) * ca)), int(round(lcy + (r_curr + 3 + bar_len) * sa)))
            cv2.line(spec_canv, p1, p2, core_c, 4, lineType=cv2.LINE_AA)

        glow = cv2.GaussianBlur(spec_canv, (0, 0), sigmaX=12, sigmaY=12)
        glow_col = np.clip(glow.astype(np.float32) * (self.dom_bgr.astype(np.float32) / 210.0), 0, 255).astype(np.uint8)
        cv2.add(spec_canv, glow_col, dst=spec_canv)
        frame[ry1:ry2, rx1:rx2] = screen_u8(frame[ry1:ry2, rx1:rx2], spec_canv)

        diam = r_curr * 2
        disc = cv2.resize(self.disc_src, (diam, diam), interpolation=cv2.INTER_AREA)
        mask = np.zeros((diam, diam), dtype=np.float32)
        cv2.circle(mask, (r_curr, r_curr), r_curr - 1, 1.0, -1, lineType=cv2.LINE_AA)
        m3 = mask[:, :, None]
        dx1, dy1 = cx - r_curr, cy - r_curr
        roi = frame[dy1:dy1 + diam, dx1:dx1 + diam]
        frame[dy1:dy1 + diam, dx1:dx1 + diam] = (disc * m3 + roi * (1.0 - m3)).astype(np.uint8)
        cv2.circle(frame, (cx, cy), r_curr, core_c, 3, lineType=cv2.LINE_AA)

        yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_I420)
        if out_yuv is not None:
            np.copyto(out_yuv, yuv)
        return yuv


def _render_worker(task):
    seg_id, start_f, end_f, cfg, feat_path, out_mp4 = task
    w, h, fps = cfg["w"], cfg["h"], cfg["fps"]
    with np.load(feat_path) as feats:
        bass_env, bass_hit, spec = feats["bass_env"], feats["bass_hit"], feats["spec"]

    if cfg["style"] == "circle-spectrum":
        renderer = CircleSpectrumRenderer(cfg["image"], w=w, h=h, fps=fps, bass_hit_arr=bass_hit)
    else:
        renderer = ScenicSpectrumRenderer(
            cfg["image"], w=w, h=h, fps=fps, bass_hit_arr=bass_hit,
            fit_mode=cfg["fit"], spec_pos=cfg["spectrum_pos"]
        )

    vflags = build_enc_flags(cfg["encoder"], preset=cfg["preset"], crf=19)
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "yuv420p", "-r", str(fps), "-i", "pipe:0",
        *vflags, "-pix_fmt", "yuv420p", "-g", str(fps * 2), out_mp4
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    out_yuv = np.empty((h * 3 // 2, w), dtype=np.uint8)
    total = end_f - start_f
    t0 = time.time()
    for idx, fi in enumerate(range(start_f, end_f)):
        renderer.render_frame_yuv(fi, float(bass_env[fi]), float(bass_hit[fi]), spec[fi], out_yuv=out_yuv)
        proc.stdin.write(out_yuv)
        if (idx + 1) % max(1, total // 5) == 0 or (idx + 1) == total:
            print(f"  [worker {seg_id}] {idx + 1}/{total} ({(idx + 1)/max(time.time() - t0, 1e-3):.1f} fps)", flush=True)
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(proc.stderr.read().decode("utf-8", errors="ignore"))
    return out_mp4


def render_spectrum_mode(args, w, h, encoder):
    t_all = time.time()
    feats = analyze_audio_reactive(args.audio, args.fps)
    n_frames = feats["n_frames"] if args.max_sec is None else min(feats["n_frames"], max(2, int(round(args.max_sec * args.fps))))

    if args.preview_frame:
        fi = min(n_frames - 1, max(0, int(round(args.preview_time * args.fps))))
        if args.style == "circle-spectrum":
            renderer = CircleSpectrumRenderer(args.image[0], w=w, h=h, fps=args.fps, bass_hit_arr=feats["bass_hit"])
        else:
            renderer = ScenicSpectrumRenderer(
                args.image[0], w=w, h=h, fps=args.fps, bass_hit_arr=feats["bass_hit"],
                fit_mode=args.fit, spec_pos=args.spectrum_pos
            )
        yuv = renderer.render_frame_yuv(fi, float(feats["bass_env"][fi]), float(feats["bass_hit"][fi]), feats["spec"][fi])
        bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(args.output)
        print(f"Saved preview frame -> {args.output}", flush=True)
        return

    with tempfile.TemporaryDirectory(prefix="spec_vis_", ignore_cleanup_errors=True) as tmpdir:
        feat_path = os.path.join(tmpdir, "features.npz")
        np.savez(feat_path, bass_env=feats["bass_env"], bass_hit=feats["bass_hit"], spec=feats["spec"])
        workers = max(1, min(args.workers, 4 if n_frames >= 1200 else 1))
        # Use libx264 when parallel workers > 1 for faster shared-CPU throughput & guaranteed identical headers
        eff_enc = "libx264" if (workers > 1 and encoder == "h264_amf") else encoder
        chunk = math.ceil(n_frames / workers)
        cfg = {
            "w": w, "h": h, "fps": args.fps, "style": args.style,
            "image": args.image[0], "encoder": eff_enc, "preset": args.preset,
            "fit": args.fit, "spectrum_pos": args.spectrum_pos,
        }
        tasks = []
        for sid in range(workers):
            sf, ef = sid * chunk, min(n_frames, (sid + 1) * chunk)
            if sf < ef:
                tasks.append((sid, sf, ef, cfg, feat_path, os.path.join(tmpdir, f"seg_{sid}.mp4")))

        seg_files = [_render_worker(tasks[0])] if len(tasks) == 1 else []
        if len(tasks) > 1:
            with concurrent.futures.ProcessPoolExecutor(max_workers=len(tasks)) as ex:
                seg_files = list(ex.map(_render_worker, tasks))

        concat_txt = os.path.join(tmpdir, "concat.txt")
        with open(concat_txt, "w", encoding="utf-8") as cf:
            for sf in seg_files:
                cf.write(f"file '{sf.replace(chr(92), '/')}'\n")
        vid_only = os.path.join(tmpdir, "video_concat.mp4")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", concat_txt, "-c", "copy", vid_only], check=True)

        audio_ext = os.path.splitext(args.audio)[1].lower()
        acodec = ["-c:a", "copy"] if audio_ext in (".m4a", ".aac", ".mp4") else ["-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-ac", "2"]
        mux_cmd = [
            "ffmpeg", "-y", "-v", "error", "-i", vid_only, "-i", args.audio,
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", *acodec,
            "-shortest", "-movflags", "+faststart", args.output
        ]
        if args.max_sec is not None:
            mux_cmd.extend(["-t", f"{args.max_sec:.3f}"])
        subprocess.run(mux_cmd, check=True)

    size_mb = os.path.getsize(args.output) / (1024 * 1024)
    print(f"DONE ({args.style}): {args.output} ({size_mb:.1f} MB) in {time.time() - t_all:.1f}s", flush=True)


def main():
    p = argparse.ArgumentParser(description="Devotional Ambient & Beat-Reactive Spectrum Video Renderer")
    p.add_argument("--audio", required=True, help="Mastered or source audio file")
    p.add_argument("--image", nargs="+", required=True, help="Thumbnail or photo path(s)")
    p.add_argument("--output", required=True, help="Output MP4 (or PNG with --preview-frame)")
    p.add_argument("--style", choices=["ambient", "scenic-spectrum", "circle-spectrum"], default="scenic-spectrum")
    p.add_argument("--spectrum-pos", choices=["bottom-center", "bottom-left", "bottom-right"], default="bottom-center")
    p.add_argument("--fit", choices=["cover", "contain-blur"], default="contain-blur")
    p.add_argument("--aspect", choices=["16:9", "9:16"], default="16:9")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--encoder", default="auto", choices=["auto", "h264_nvenc", "h264_amf", "h264_qsv", "h264_videotoolbox", "libx264"])
    p.add_argument("--preset", default="superfast")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--preview-frame", action="store_true")
    p.add_argument("--preview-time", type=float, default=15.0)
    p.add_argument("--max-sec", type=float, default=None)
    args = p.parse_args()

    w, h = (1920, 1080) if args.aspect == "16:9" else (1080, 1920)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    enc = detect_hw_encoder() if args.encoder == "auto" else args.encoder

    if args.style == "ambient":
        render_ambient_mode(args, w, h, enc)
    else:
        render_spectrum_mode(args, w, h, enc)


if __name__ == "__main__":
    main()
