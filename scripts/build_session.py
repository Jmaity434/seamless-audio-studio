#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generalized long-form audio arrangement, transition, Seam QA, and loudness mastering pipeline.
Builds an energy-paced devotional/musical session from analysis.json:
  Opening/Vandana -> Build -> Peak/Dhun -> Cooldown -> Outro/Samapan
Supports onset-aligned equal-power beat crossfades, auto-tuned tanpura/ambient breath bridges,
two-pass FFmpeg loudnorm (-14 LUFS / -1.5 dBTP), AAC 256k stereo output, Seam QA reports,
20-second audition previews, and YouTube-ready chapters.txt.
"""

import argparse
import json
import os
import subprocess
import time

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

SR = 48000
SEG_NORM_LUFS = -14.5
MICRO_FADE_MS = 8.0
ONSET_SEARCH_MS = 100.0


def has_ffmpeg_filter(filter_name):
    res = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True)
    return filter_name in (res.stdout + res.stderr)


def pick_phrase_bounds(track, prefer_section="full"):
    """Select musical in/out boundaries using analyzed dips and leading/trailing silence."""
    dur = float(track["duration_sec"])
    lead = float(track.get("leading_silence_sec", 0.0))
    trail = float(track.get("trailing_silence_sec", 0.0))
    dips = [d["time_sec"] for d in track.get("dip_candidates", []) if 4.0 < d["time_sec"] < dur - 5.0]

    s_in = max(0.0, lead - 0.12) if lead > 0.25 else 0.0
    s_out = max(s_in + min(dur * 0.5, 4.0), dur - max(0.0, trail - 0.15))

    if dur <= 22.0 or prefer_section == "full":
        return round(s_in, 3), round(s_out, 3)

    if prefer_section == "opening" and dips:
        candidates = [d for d in dips if dur * 0.45 <= d <= dur * 0.90]
        if candidates:
            return round(s_in, 3), round(candidates[-1], 3)
    elif prefer_section == "body" and len(dips) >= 1:
        in_cands = [d for d in dips if dur * 0.12 <= d <= dur * 0.55]
        out_cands = [d for d in dips if dur * 0.65 <= d <= dur * 0.96]
        bi = in_cands[0] if in_cands else s_in
        bo = out_cands[-1] if out_cands else s_out
        if bo - bi >= max(12.0, dur * 0.35):
            return round(bi, 3), round(bo, 3)
    elif prefer_section == "core" and len(dips) >= 1:
        in_cands = [d for d in dips if dur * 0.15 <= d <= dur * 0.48]
        bi = in_cands[0] if in_cands else s_in
        return round(bi, 3), round(s_out, 3)

    return round(s_in, 3), round(s_out, 3)


def semitone_distance(t_a, t_b):
    idx_a = int(t_a.get("key_estimate", {}).get("tonic_idx", 0))
    idx_b = int(t_b.get("key_estimate", {}).get("tonic_idx", 0))
    diff = abs(idx_a - idx_b) % 12
    return min(diff, 12 - diff)


def choose_transition(prev_track, curr_track, seg_in, prev_bpm, curr_bpm):
    """Choose beat crossfade vs breath/drone bridge based on entry silence, key, and tempo."""
    ratio = curr_bpm / max(prev_bpm, 1.0)
    bar_sec = min(4.0, max(1.6, round(60.0 / max(curr_bpm, 45.0) * 4.0, 3)))
    semi = semitone_distance(prev_track, curr_track)
    curr_lead = float(curr_track.get("leading_silence_sec", 0.0))

    # Avoid clipping crisp 0.00s vocal/melody entries or forcing mismatched keys/tempos
    if (seg_in < 0.35 and curr_lead < 0.25) or semi > 2 or ratio < 0.90 or ratio > 1.11:
        return round(min(2.6, bar_sec), 3), "breath_bridge"
    return bar_sec, "beat"


def auto_plan_session(tracks, target_sec):
    """Build an authentic long-form session arc from any 1..N analyzed tracks."""
    # Order tracks gently from lowest intensity/tempo to highest
    ranked = sorted(
        tracks,
        key=lambda t: (float(t.get("mean_onset_density", 2.0)), float(t.get("tempo_bpm", 90.0)))
    )
    opener = ranked[0]
    closer = ranked[0] if len(ranked) == 1 else ranked[0]

    # Build rotation pool preferring alternating distinct tracks
    if len(ranked) == 1:
        pool = [ranked[0]]
    else:
        pool = ranked

    opening_target = target_sec * 0.08
    build_target = target_sec * 0.40
    peak_target = target_sec * 0.38
    # Remaining ~14% -> Cooldown & Outro

    schedule = []
    elapsed = 0.0

    def add_seg(phase, trk, mode_hint="full", tempo_factor=1.0, reason=""):
        nonlocal elapsed
        s_in, s_out = pick_phrase_bounds(trk, prefer_section=mode_hint)
        eff_dur = max(1.0, (s_out - s_in) / tempo_factor)
        if not schedule:
            xfade, ttype, ov = 0.0, "none", 0.0
            eff_bpm = float(trk["tempo_bpm"]) * tempo_factor
        else:
            prev = schedule[-1]
            prev_trk = prev["_trk"]
            prev_bpm = float(prev_trk["tempo_bpm"]) * prev["tempo_factor"]
            eff_bpm = float(trk["tempo_bpm"]) * tempo_factor
            xfade, ttype = choose_transition(prev_trk, trk, s_in, prev_bpm, eff_bpm)
            if ttype == "breath_bridge":
                ov = min(0.65, eff_dur * 0.2)
            else:
                xfade = min(xfade, eff_dur * 0.35, prev["raw_dur"] * 0.35)
                ov = xfade
        schedule.append({
            "phase": phase,
            "track_id": trk["track_id"],
            "_trk": trk,
            "in_sec": s_in,
            "out_sec": s_out,
            "tempo_factor": round(tempo_factor, 3),
            "xfade_sec": round(xfade, 3),
            "transition_type": ttype,
            "reason": reason,
            "raw_dur": eff_dur,
            "overlap": ov,
        })
        elapsed += eff_dur - ov

    # 1. Opening
    while elapsed < opening_target or not schedule:
        tf = 0.97 if float(opener["duration_sec"]) > 20 else 1.0
        add_seg(
            "Vandana & Opening", opener, mode_hint="opening" if opener["duration_sec"] > 35 else "full",
            tempo_factor=tf,
            reason="Spacious opening invocation establishing tonic & devotional mood"
        )
        if elapsed >= target_sec * 0.65:
            break

    # 2. Build (alternate pool evenly, ramp 0.985 -> 1.02)
    step_idx = 1 if len(pool) > 1 else 0
    while elapsed < opening_target + build_target and elapsed < target_sec * 0.80:
        trk = pool[step_idx % len(pool)]
        prog = min(1.0, max(0.0, (elapsed - opening_target) / max(build_target, 1.0)))
        tf = 0.985 + 0.035 * prog
        hint = "full" if (step_idx % 2 == 1 or trk["duration_sec"] < 40) else "body"
        add_seg(
            "Devotional Build", trk, mode_hint=hint, tempo_factor=tf,
            reason="Steady call-and-response expansion lifting energy smoothly"
        )
        step_idx += 1

    # 3. Peak (1.02 -> 1.045 -> 1.015)
    peak_pool = ranked[::-1] if len(ranked) > 1 else pool
    while elapsed < opening_target + build_target + peak_target and elapsed < target_sec * 0.88:
        trk = peak_pool[step_idx % len(peak_pool)]
        prog = min(1.0, max(0.0, (elapsed - (opening_target + build_target)) / max(peak_target, 1.0)))
        arc = np.sin(np.pi * prog)
        tf = 1.015 + 0.030 * arc
        hint = "core" if (step_idx % 3 == 0 and trk["duration_sec"] > 45) else "full"
        add_seg(
            "Dhun & Sankirtan Peak", trk, mode_hint=hint, tempo_factor=tf,
            reason="High-fervor peak arrangement sustaining continuous kirtan drive"
        )
        step_idx += 1

    # 4. Cooldown & Samapan Outro
    rem = target_sec - elapsed
    if rem > max(12.0, float(closer["duration_sec"]) * 0.5):
        trk = pool[step_idx % len(pool)]
        add_seg(
            "Peaceful Cooldown", trk, mode_hint="body" if trk["duration_sec"] > 40 else "full",
            tempo_factor=0.985,
            reason="Warm unhurried transition softening intensity toward closure"
        )
        step_idx += 1

    while elapsed < target_sec - 2.0:
        add_seg(
            "Serene Samapan (Outro)", closer, mode_hint="full", tempo_factor=0.96,
            reason="Gentle cadence return & peaceful closing fade-out"
        )
        if len(schedule) > 200:
            break

    # Fine-tune tempo factors cleanly in [0.95, 1.05] to match target_sec closely before final trim/fade
    est = sum(s["raw_dur"] - s["overlap"] for s in schedule)
    if len(schedule) >= 3 and abs(target_sec - est) > 1.0:
        mid_indices = list(range(1, len(schedule) - 1))
        mid_dur = sum(schedule[i]["raw_dur"] for i in mid_indices)
        desired_mid = mid_dur + (target_sec - est)
        if desired_mid > 5.0:
            ratio = mid_dur / desired_mid
            for i in mid_indices:
                new_tf = float(np.clip(schedule[i]["tempo_factor"] * ratio, 0.95, 1.05))
                schedule[i]["tempo_factor"] = round(new_tf, 3)

    return schedule


def normalize_track_to_lufs(wav_path, measured_lufs, target_lufs=SEG_NORM_LUFS):
    y, _ = sf.read(wav_path, dtype="float32")
    if y.ndim == 1:
        y = np.column_stack([y, y])
    y = y - np.mean(y, axis=0, keepdims=True)
    gain = 10.0 ** ((target_lufs - measured_lufs) / 20.0)
    # Soft safety ceiling to avoid extreme amplification on ultra-quiet clips
    gain = min(gain, 4.0)
    return (y * gain).astype(np.float32)


def get_stretched_track(track_id, tempo_factor, norm_wav_path, stretch_dir, use_rubberband):
    key = f"{track_id}_tf{tempo_factor:.4f}.wav"
    out_wav = os.path.join(stretch_dir, key)
    if not os.path.exists(out_wav):
        if abs(tempo_factor - 1.0) < 1e-4:
            cmd = [
                "ffmpeg", "-y", "-v", "error", "-i", norm_wav_path,
                "-ar", str(SR), "-ac", "2", "-c:a", "pcm_f32le", out_wav
            ]
        else:
            if use_rubberband:
                filt = (
                    f"rubberband=tempo={tempo_factor:.6f}:pitch=1.0:"
                    "transients=mixed:formant=preserved:pitchq=consistency:channels=together"
                )
            else:
                filt = f"atempo={tempo_factor:.6f}"
            cmd = [
                "ffmpeg", "-y", "-v", "error", "-i", norm_wav_path,
                "-af", filt, "-ar", str(SR), "-ac", "2", "-c:a", "pcm_f32le", out_wav
            ]
        subprocess.run(cmd, check=True)
    y, _ = sf.read(out_wav, dtype="float32")
    return y


def apply_micro_fades(buf, ms=MICRO_FADE_MS):
    n = min(int(round(ms * 0.001 * SR)), len(buf) // 4)
    if n <= 1:
        return buf
    w = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
    out = buf.copy()
    out[:n] *= w
    out[-n:] *= w[::-1]
    return out


def compute_onset_envelope(sig_mono, hop=240):
    n_frames = max(1, (len(sig_mono) - hop * 2) // hop)
    if n_frames <= 1:
        return np.zeros(1, dtype=np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(sig_mono[: n_frames * hop + hop], hop * 2)[::hop]
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    return np.maximum(0.0, np.diff(np.log1p(rms * 25.0), prepend=rms[0]))


def align_by_onset(out_tail, in_head, search_ms=ONSET_SEARCH_MS):
    max_shift = int(round(search_ms * 0.001 * SR))
    win = min(len(out_tail), len(in_head) - 2 * max_shift)
    if win < SR // 2:
        return 0
    hop = 240
    a_env = compute_onset_envelope(out_tail[-win:].mean(axis=1), hop=hop)
    best_shift = 0
    best_corr = -1e18
    step_frames = max(1, max_shift // hop)
    center = max_shift
    for k in range(-step_frames, step_frames + 1):
        s_idx = center + k * hop
        sl = in_head[s_idx : s_idx + win]
        if len(sl) < win:
            continue
        b_env = compute_onset_envelope(sl.mean(axis=1), hop=hop)
        m = min(len(a_env), len(b_env))
        if m == 0:
            continue
        score = float(np.dot(a_env[:m], b_env[:m]))
        if score > best_corr:
            best_corr = score
            best_shift = k * hop
    return best_shift


def generate_tanpura_drone(n_samples, root_hz=138.59, level_db=-22.5):
    if n_samples < 64:
        return np.zeros((n_samples, 2), dtype=np.float32)
    t = np.arange(n_samples, dtype=np.float64) / SR
    drone = (
        0.54 * np.sin(2.0 * np.pi * root_hz * t)
        + 0.30 * np.sin(2.0 * np.pi * (root_hz * 1.4983) * t + 0.6)
        + 0.12 * np.sin(2.0 * np.pi * (root_hz * 2.0) * t + 1.2)
        + 0.04 * np.sin(2.0 * np.pi * (root_hz * 3.0) * t + 2.0)
    )
    drone *= 0.88 + 0.12 * np.sin(2.0 * np.pi * 0.2 * t)
    hi_cut = min(900.0, root_hz * 6.0)
    lo_cut = max(60.0, root_hz * 0.65)
    sos = butter(3, [lo_cut, hi_cut], btype="bandpass", fs=SR, output="sos")
    drone = sosfiltfilt(sos, drone)
    rms_now = float(np.sqrt(np.mean(drone ** 2))) + 1e-12
    drone = drone * ((10.0 ** (level_db / 20.0)) / rms_now)
    bell = np.sin(np.pi * np.linspace(0.0, 1.0, n_samples)) ** 1.15
    drone = (drone * bell).astype(np.float32)
    d_smp = int(0.004 * SR)
    r_ch = np.roll(drone, d_smp)
    r_ch[:d_smp] = drone[:d_smp] * 0.5
    return np.column_stack([drone, r_ch]).astype(np.float32)


def measure_seam_qa(mix_buf, seam_sample, xfade_samples, meta):
    pre_len = 2 * SR
    post_len = 2 * SR
    half_x = xfade_samples // 2
    seam_start = max(0, seam_sample - half_x)
    seam_end = min(len(mix_buf), seam_sample + half_x)

    pre_slice = mix_buf[max(0, seam_start - pre_len) : seam_start]
    post_slice = mix_buf[seam_end : min(len(mix_buf), seam_end + post_len)]
    pre_rms = float(np.sqrt(np.mean(pre_slice ** 2) + 1e-12)) if len(pre_slice) else 1e-6
    post_rms = float(np.sqrt(np.mean(post_slice ** 2) + 1e-12)) if len(post_slice) else 1e-6
    pre_db = round(20.0 * np.log10(max(pre_rms, 1e-9)), 2)
    post_db = round(20.0 * np.log10(max(post_rms, 1e-9)), 2)
    step_db = round(abs(post_db - pre_db), 2)

    ov_slice = mix_buf[seam_start:seam_end]
    def mono_drop_db(arr):
        if len(arr) < 16:
            return 0.0
        st_rms = float(np.sqrt(np.mean(arr ** 2) + 1e-12))
        mn_rms = float(np.sqrt(np.mean((0.5 * (arr[:, 0] + arr[:, 1])) ** 2) + 1e-12))
        return 20.0 * np.log10(max(st_rms / mn_rms, 1e-9))

    ov_drop = mono_drop_db(ov_slice)
    dry_drop = 0.5 * (mono_drop_db(pre_slice) + mono_drop_db(post_slice))
    excess_phase_drop = round(max(0.0, ov_drop - dry_drop), 2)

    win50 = int(0.05 * SR)
    def bed10_db(arr):
        if len(arr) < win50 * 5:
            return -60.0
        mono = arr.mean(axis=1)
        n = len(mono) // win50
        blocks = mono[: n * win50].reshape(n, win50)
        vals = 20.0 * np.log10(np.maximum(np.sqrt(np.mean(blocks ** 2, axis=1)), 1e-9))
        return float(np.percentile(vals, 10))

    pre10 = mix_buf[max(0, seam_start - 10 * SR) : seam_start]
    post10 = mix_buf[seam_end : min(len(mix_buf), seam_end + 10 * SR)]
    bed10_diff = round(abs(bed10_db(post10) - bed10_db(pre10)), 2)

    chk_s0 = max(2, seam_start - int(0.25 * SR))
    chk_s1 = min(len(mix_buf) - 2, seam_end + int(0.25 * SR))
    chk = mix_buf[chk_s0:chk_s1]
    if len(chk) > 4:
        d2 = np.abs(chk[2:] - 2.0 * chk[1:-1] + chk[:-2])
        local_rms = float(np.sqrt(np.mean(chk ** 2) + 1e-12))
        isolated_clicks = int(np.sum(np.max(d2, axis=1) > max(0.30, 8.0 * local_rms)))
    else:
        isolated_clicks = 0

    passed = (step_db <= 1.5) and (excess_phase_drop <= 3.0) and (bed10_diff <= 3.0) and (isolated_clicks == 0)
    risk = round(step_db * 1.4 + bed10_diff * 0.6 + excess_phase_drop * 0.8 + isolated_clicks * 10.0, 2)
    return {
        "seam_id": meta["seam_id"],
        "mode": meta["mode"],
        "beat_shift_ms": meta["beat_shift_ms"],
        "time_sec": round(seam_sample / SR, 3),
        "from_song": meta["from_song"],
        "to_song": meta["to_song"],
        "rms_pre_db": pre_db,
        "rms_post_db": post_db,
        "rms_step_db": step_db,
        "excess_mono_phase_drop_db": excess_phase_drop,
        "noise_floor_bed10_diff_db": bed10_diff,
        "isolated_clicks": isolated_clicks,
        "risk_score": risk,
        "pass": bool(passed),
    }


def main():
    p = argparse.ArgumentParser(description="Assemble, Seam-QA, and master a continuous audio session")
    p.add_argument("--analysis", required=True, help="Path to analysis.json")
    p.add_argument("--output", required=True, help="Job output directory")
    p.add_argument("--target-min", type=float, default=30.0, help="Target session duration in minutes (default: 30)")
    p.add_argument("--target-sec", type=float, default=None, help="Exact target duration in seconds (overrides --target-min)")
    p.add_argument("--lufs", type=float, default=-14.0, help="Target integrated LUFS (default: -14.0)")
    p.add_argument("--true-peak", type=float, default=-1.5, help="Target true peak dBTP (default: -1.5)")
    p.add_argument("--plan", default=None, help="Optional custom plan JSON with segments list")
    p.add_argument("--dry-qa", action="store_true", help="Run Seam QA & previews without final loudnorm/AAC encode")
    args = p.parse_args()

    t_start = time.time()
    target_sec = float(args.target_sec) if args.target_sec is not None else float(args.target_min) * 60.0
    job_dir = os.path.abspath(args.output)
    cache_dir = os.path.join(job_dir, ".cache")
    stretch_dir = os.path.join(cache_dir, "stretch_cache")
    seam_dir = os.path.join(job_dir, "seam_previews")
    for d in (job_dir, stretch_dir, seam_dir):
        os.makedirs(d, exist_ok=True)

    with open(args.analysis, encoding="utf-8") as f:
        analysis = json.load(f)
    tracks = analysis["tracks"]
    track_meta = {t["track_id"]: t for t in tracks}

    if args.plan:
        with open(args.plan, encoding="utf-8") as pf:
            custom = json.load(pf)
        segs = custom["segments"]
    else:
        segs = auto_plan_session(tracks, target_sec)

    use_rb = has_ffmpeg_filter("rubberband")
    print(f"Building {target_sec:.1f}s session ({len(segs)} segments) | rubberband={use_rb}", flush=True)

    norm_paths = {}
    for tid, tm in track_meta.items():
        npath = os.path.join(stretch_dir, f"{tid}_norm.wav")
        if not os.path.exists(npath):
            y_norm = normalize_track_to_lufs(tm["wav_path"], tm["integrated_lufs"], SEG_NORM_LUFS)
            sf.write(npath, y_norm, SR, subtype="FLOAT")
        norm_paths[tid] = npath

    stretched_cache = {}
    for s in segs:
        key = (s["track_id"], s["tempo_factor"])
        if key not in stretched_cache:
            stretched_cache[key] = get_stretched_track(s["track_id"], s["tempo_factor"], norm_paths[s["track_id"]], stretch_dir, use_rb)

    max_buf_len = int((target_sec + max(120.0, target_sec * 0.25)) * SR)
    mix = np.zeros((max_buf_len, 2), dtype=np.float32)

    plan_records = []
    seam_records_meta = []
    cursor = 0
    for idx, s in enumerate(segs):
        tid = s["track_id"]
        tf = float(s["tempo_factor"])
        xfade_sec = float(s["xfade_sec"])
        mode = s["transition_type"]
        full_buf = stretched_cache[(tid, tf)]
        s0 = max(0, int(round((float(s["in_sec"]) / tf) * SR)))
        s1 = min(len(full_buf), int(round((float(s["out_sec"]) / tf) * SR)))

        shift_ms = 0.0
        if idx > 0 and mode == "beat" and xfade_sec > 0.0:
            xfade_smp = int(round(xfade_sec * SR))
            margin = int(round(ONSET_SEARCH_MS * 0.001 * SR))
            s0_pad = max(0, s0 - margin)
            in_probe = full_buf[s0_pad : min(len(full_buf), s0 + xfade_smp + margin)]
            out_tail = mix[max(0, cursor - xfade_smp) : cursor]
            if (s0 - s0_pad) >= margin and len(in_probe) >= xfade_smp + 2 * margin:
                shift_smp = align_by_onset(out_tail, in_probe)
                s0 = max(0, s0 + shift_smp)
                shift_ms = round(shift_smp * 1000.0 / SR, 1)

        seg_buf = full_buf[s0:s1].copy()
        if len(seg_buf) < SR // 2:
            continue
        seg_buf -= np.mean(seg_buf, axis=0, keepdims=True)
        seg_buf = apply_micro_fades(seg_buf, MICRO_FADE_MS)
        drone_hz = float(track_meta[tid].get("drone_hz", 138.59))

        if idx == 0 or cursor == 0:
            fi = min(int(0.35 * SR), len(seg_buf))
            seg_buf[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
            mix[: len(seg_buf)] = seg_buf
            seg_start_smp = 0
            cursor = len(seg_buf)
        else:
            if mode == "breath_bridge":
                rel_smp = min(int(round(xfade_sec * SR)), cursor // 2)
                ov_smp = min(int(round(0.65 * SR)), len(seg_buf) // 3, rel_smp)
                fade_start = cursor - rel_smp
                u_rel = np.linspace(0.0, 1.0, rel_smp, dtype=np.float32)[:, None]
                w_out = (np.maximum(0.0, np.cos(0.5 * np.pi * u_rel)) ** 1.1).astype(np.float32)
                mix[fade_start:cursor] *= w_out

                drone_len = min(len(mix) - fade_start, rel_smp + min(12 * SR, len(seg_buf)))
                mix[fade_start : fade_start + drone_len] += generate_tanpura_drone(
                    drone_len, root_hz=drone_hz, level_db=-22.5
                )

                seg_start_smp = cursor - ov_smp
                in_fade = min(int(0.09 * SR), len(seg_buf))
                seg_buf[:in_fade] *= np.sin(0.5 * np.pi * np.linspace(0.0, 1.0, in_fade, dtype=np.float32))[:, None]
                mix[seg_start_smp : seg_start_smp + ov_smp] += seg_buf[:ov_smp]
                rest_len = len(seg_buf) - ov_smp
                mix[cursor : cursor + rest_len] = seg_buf[ov_smp:]
                seam_center = fade_start + (rel_smp - ov_smp) // 2 + ov_smp // 2
                qa_win = max(1, ov_smp)
                cursor += rest_len
            else:
                xfade_smp = max(1, min(int(round(xfade_sec * SR)), cursor // 2, len(seg_buf) // 2))
                seg_start_smp = cursor - xfade_smp
                u = np.linspace(0.0, 1.0, xfade_smp, dtype=np.float32)[:, None]
                w_out = np.maximum(0.0, np.cos(0.5 * np.pi * u)).astype(np.float32)
                w_in = np.sin(0.5 * np.pi * u).astype(np.float32)
                mix[seg_start_smp:cursor] = mix[seg_start_smp:cursor] * w_out + seg_buf[:xfade_smp] * w_in
                rest_len = len(seg_buf) - xfade_smp
                mix[cursor : cursor + rest_len] = seg_buf[xfade_smp:]
                seam_center = seg_start_smp + xfade_smp // 2
                qa_win = xfade_smp
                cursor += rest_len

            seam_records_meta.append({
                "seam_id": len(seam_records_meta) + 1,
                "mode": mode,
                "beat_shift_ms": shift_ms,
                "seam_sample": int(seam_center),
                "xfade_samples": int(qa_win),
                "from_song": plan_records[-1]["source_song"],
                "to_song": track_meta[tid]["filename"],
            })

        plan_records.append({
            "order": len(plan_records) + 1,
            "phase": s["phase"],
            "track_id": tid,
            "source_song": track_meta[tid]["filename"],
            "in_sec": round(float(s["in_sec"]), 3),
            "out_sec": round(float(s["out_sec"]), 3),
            "tempo_factor": tf,
            "raw_bpm": track_meta[tid]["tempo_bpm"],
            "eff_bpm": round(track_meta[tid]["tempo_bpm"] * tf, 2),
            "transition_type": mode,
            "transition_sec": xfade_sec,
            "beat_shift_ms": shift_ms,
            "reason": s["reason"],
            "timeline_start_sec": round(seg_start_smp / SR, 3),
            "timeline_end_sec": round(cursor / SR, 3),
            "duration_sec": round((cursor - seg_start_smp) / SR, 3),
        })

    target_smp = int(round(target_sec * SR))
    fade_sec = min(9.0, max(2.0, target_sec * 0.15))
    fade_n = int(round(fade_sec * SR))
    if cursor >= target_smp:
        mix = mix[:target_smp].copy()
        fade_n = min(fade_n, len(mix) // 2)
        fade_curve = (np.maximum(0.0, np.cos(0.5 * np.pi * np.linspace(0.0, 1.0, fade_n))) ** 1.4).astype(np.float32)[:, None]
        mix[-fade_n:] *= fade_curve
    else:
        out_mix = np.zeros((target_smp, 2), dtype=np.float32)
        out_mix[:cursor] = mix[:cursor]
        tail_fade = min(len(out_mix), max(fade_n, target_smp - cursor + int(2 * SR)))
        curve = (np.maximum(0.0, np.cos(0.5 * np.pi * np.linspace(0.0, 1.0, tail_fade))) ** 1.5).astype(np.float32)[:, None]
        out_mix[-tail_fade:] *= curve
        mix = out_mix

    plan_records[-1]["timeline_end_sec"] = round(len(mix) / SR, 3)
    plan_records[-1]["duration_sec"] = round(len(mix) / SR - plan_records[-1]["timeline_start_sec"], 3)

    for fn in os.listdir(seam_dir):
        if fn.endswith(".wav"):
            os.remove(os.path.join(seam_dir, fn))

    seam_results = []
    for sm in seam_records_meta:
        res = measure_seam_qa(mix, sm["seam_sample"], sm["xfade_samples"], sm)
        seam_results.append(res)
        p0 = max(0, sm["seam_sample"] - 10 * SR)
        p1 = min(len(mix), sm["seam_sample"] + 10 * SR)
        sf.write(os.path.join(seam_dir, f"seam_{sm['seam_id']:02d}.wav"), mix[p0:p1], SR, subtype="PCM_16")
    outro_len = min(len(mix), 20 * SR)
    sf.write(os.path.join(seam_dir, "seam_outro.wav"), mix[-outro_len:], SR, subtype="PCM_16")

    top3 = sorted(seam_results, key=lambda r: r["risk_score"], reverse=True)[:3]
    top3_ids = [r["seam_id"] for r in top3]
    all_pass = all(r["pass"] for r in seam_results)
    pass_cnt = sum(1 for r in seam_results if r["pass"])
    print(f"SEAM_QA | dur={len(mix)/SR:.2f}s | Pass={pass_cnt}/{len(seam_results)} | Top3Risk={top3_ids}", flush=True)

    with open(os.path.join(job_dir, "seam_qa.json"), "w", encoding="utf-8") as f:
        json.dump({
            "total_seams": len(seam_results),
            "all_pass": bool(all_pass),
            "top3_risky_seam_ids": top3_ids,
            "seams": seam_results,
        }, f, ensure_ascii=False, indent=2)

    if args.dry_qa:
        return

    raw_wav = os.path.join(cache_dir, "raw_assembled.wav")
    master_wav = os.path.join(cache_dir, "master_audio.wav")
    out_m4a = os.path.join(job_dir, "master_audio.m4a")
    sf.write(raw_wav, mix, SR, subtype="FLOAT")

    hp_comp = "highpass=f=28,acompressor=threshold=-18dB:ratio=1.5:attack=25:release=220:makeup=0.8dB"
    p1_res = subprocess.run([
        "ffmpeg", "-y", "-v", "info", "-i", raw_wav,
        "-af", f"{hp_comp},loudnorm=I={args.lufs}:TP={args.true_peak}:LRA=7:print_format=json",
        "-f", "null", "-"
    ], capture_output=True, text=True, check=True)
    stderr_txt = p1_res.stderr
    ln_stats = json.loads(stderr_txt[stderr_txt.rfind("{") : stderr_txt.rfind("}") + 1])

    pass2_af = (
        f"{hp_comp},loudnorm=I={args.lufs}:TP={args.true_peak}:LRA=7:"
        f"measured_I={ln_stats['input_i']}:measured_TP={ln_stats['input_tp']}:"
        f"measured_LRA={ln_stats['input_lra']}:measured_thresh={ln_stats['input_thresh']}:"
        f"offset={ln_stats['target_offset']}:linear=true"
    )
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-i", raw_wav,
        "-af", pass2_af, "-ar", str(SR), "-ac", "2", "-c:a", "pcm_f32le", master_wav
    ], check=True)
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-i", master_wav,
        "-c:a", "aac", "-b:a", "256k", "-ar", str(SR), "-ac", "2", "-movflags", "+faststart", out_m4a
    ], check=True)

    master_pcm, _ = sf.read(master_wav, dtype="float32")
    meter = pyln.Meter(SR)
    final_lufs = round(float(meter.integrated_loudness(master_pcm.astype(np.float64))), 2)
    final_peak_db = round(20.0 * np.log10(max(float(np.max(np.abs(master_pcm))), 1e-9)), 2)

    with open(os.path.join(job_dir, "plan.json"), "w", encoding="utf-8") as f:
        json.dump({
            "target_duration_sec": target_sec,
            "actual_duration_sec": round(len(master_pcm) / SR, 3),
            "master_lufs": final_lufs,
            "master_pcm_peak_dbfs": final_peak_db,
            "segments": plan_records,
        }, f, ensure_ascii=False, indent=2)

    with open(os.path.join(job_dir, "chapters.txt"), "w", encoding="utf-8") as f:
        for pr in plan_records:
            sec_int = int(round(pr["timeline_start_sec"]))
            h, rem = divmod(sec_int, 3600)
            m, sec_rem = divmod(rem, 60)
            f.write(f"{h:02d}:{m:02d}:{sec_rem:02d} - Part {pr['order']:02d}: {pr['phase']} ({pr['source_song']}, {pr['eff_bpm']} BPM)\n")

    print(
        f"AUDIO_DONE in {time.time() - t_start:.1f}s | {out_m4a} | "
        f"dur={len(master_pcm)/SR:.2f}s | LUFS={final_lufs} | Peak={final_peak_db}dBFS",
        flush=True,
    )


if __name__ == "__main__":
    main()
