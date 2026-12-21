#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generalized multi-track musical & acoustic analyzer for long-form seamless session assembly.
Scans input folder(s) or explicit audio file paths, decodes to 48 kHz float32 PCM,
and extracts tempo curves, beat grids, key/drone estimates, energy phases, noise floor,
natural ending type, and phrase-dip cut candidates into analysis.json.
"""

import argparse
import json
import os
import subprocess
import time

import librosa
import numpy as np
import pyloudnorm as pyln
import soundfile as sf

SUPPORTED_AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wma"}
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# C2..B2 octave frequencies for warm tanpura / ambient drone synthesis
OCTAVE2_HZ = [65.41, 69.30, 73.42, 77.78, 82.41, 87.31, 92.50, 98.00, 103.83, 110.00, 116.54, 123.47]


def collect_audio_files(inputs):
    files = []
    for item in inputs:
        p = os.path.abspath(item)
        if os.path.isdir(p):
            for name in sorted(os.listdir(p)):
                if name.startswith("."):
                    continue
                fp = os.path.join(p, name)
                if os.path.isfile(fp) and os.path.splitext(name)[1].lower() in SUPPORTED_AUDIO_EXTS:
                    files.append(fp)
        elif os.path.isfile(p) and os.path.splitext(p)[1].lower() in SUPPORTED_AUDIO_EXTS:
            files.append(p)
    # Deduplicate preserving order
    seen = set()
    unique = []
    for f in files:
        norm = os.path.normcase(os.path.abspath(f))
        if norm not in seen:
            seen.add(norm)
            unique.append(f)
    return unique


def decode_to_wav(src_path, dst_wav, sample_rate=48000):
    if not os.path.exists(dst_wav):
        cmd = [
            "ffmpeg", "-y", "-v", "error", "-i", src_path,
            "-vn", "-ar", str(sample_rate), "-ac", "2", "-c:a", "pcm_f32le", dst_wav
        ]
        subprocess.run(cmd, check=True)
    audio, sr = sf.read(dst_wav, dtype="float32")
    if audio.ndim == 1:
        audio = np.column_stack([audio, audio])
    return audio, sr


def estimate_key_and_drone(mono, sr):
    chroma = librosa.feature.chroma_cqt(y=mono, sr=sr, hop_length=2048)
    chroma_mean = chroma.mean(axis=1)
    y_low = librosa.effects.harmonic(mono, margin=3.0)
    chroma_harm = librosa.feature.chroma_cqt(
        y=y_low, sr=sr, hop_length=2048, fmin=librosa.note_to_hz("C2"), n_octaves=4
    )
    harm_mean = chroma_harm.mean(axis=1)
    drone_idx = int(np.argmax(harm_mean))

    best = {"key": "C major", "tonic_idx": 0, "corr": -1.0}
    for i in range(12):
        maj_rot = np.roll(MAJOR_PROFILE, i)
        min_rot = np.roll(MINOR_PROFILE, i)
        cmaj = float(np.corrcoef(chroma_mean, maj_rot)[0, 1])
        cmin = float(np.corrcoef(chroma_mean, min_rot)[0, 1])
        if cmaj > best["corr"]:
            best = {"key": f"{NOTE_NAMES[i]} major", "tonic_idx": i, "corr": round(cmaj, 3)}
        if cmin > best["corr"]:
            best = {"key": f"{NOTE_NAMES[i]} minor", "tonic_idx": i, "corr": round(cmin, 3)}

    drone_hz = round(OCTAVE2_HZ[drone_idx] * 2.0, 2)  # C3..B3 comfortable low-mid drone root
    return best, NOTE_NAMES[drone_idx], drone_hz, [round(float(x), 3) for x in chroma_mean]


def analyze_track(track_id, path, wav_dir, sample_rate=48000):
    t0 = time.time()
    wav_path = os.path.join(wav_dir, f"{track_id}.wav")
    audio, sr = decode_to_wav(path, wav_path, sample_rate=sample_rate)
    duration = len(audio) / sr
    mono = audio.mean(axis=1)

    peak_lin = float(np.max(np.abs(audio)))
    peak_db = round(20.0 * np.log10(max(peak_lin, 1e-9)), 2)

    meter = pyln.Meter(sr)
    if duration >= 0.45:
        lufs = round(float(meter.integrated_loudness(audio.astype(np.float64))), 2)
    else:
        rms_all = float(np.sqrt(np.mean(audio ** 2))) + 1e-9
        lufs = round(20.0 * np.log10(rms_all), 2)
    if not np.isfinite(lufs):
        lufs = -24.0

    n_sec = max(1, int(np.ceil(duration)))
    rms_curve = []
    for s in range(n_sec):
        seg = mono[s * sr : min(len(mono), (s + 1) * sr)]
        if len(seg) == 0:
            break
        r = float(np.sqrt(np.mean(seg ** 2)))
        rms_curve.append(round(20.0 * np.log10(max(r, 1e-9)), 2))

    thresh_lin = 10.0 ** (-50.0 / 20.0)
    idx_active = np.where(np.abs(mono) > thresh_lin)[0]
    lead_sil = round(float(idx_active[0] / sr), 3) if len(idx_active) else 0.0
    trail_sil = round(float((len(mono) - 1 - idx_active[-1]) / sr), 3) if len(idx_active) else 0.0

    sr22 = 22050
    y22 = librosa.resample(mono, orig_sr=sr, target_sr=sr22)
    hop = 512
    onset_env = librosa.onset.onset_strength(y=y22, sr=sr22, hop_length=hop)
    tempo_arr, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr22, hop_length=hop)
    main_tempo = round(float(np.atleast_1d(tempo_arr)[0]), 2)
    if not np.isfinite(main_tempo) or main_tempo <= 0.0:
        main_tempo = 90.0
    beat_times = [round(float(t), 3) for t in librosa.frames_to_time(beat_frames, sr=sr22, hop_length=hop)]

    tempogram = librosa.feature.tempogram(onset_envelope=onset_env, sr=sr22, hop_length=hop)
    tg_mean = tempogram.mean(axis=1)
    freqs = librosa.tempo_frequencies(tempogram.shape[0], sr=sr22, hop_length=hop)
    valid = (freqs >= 45.0) & (freqs <= 210.0)
    cand_idx = np.argsort(tg_mean * valid)[::-1][:5]
    tempo_candidates = [round(float(freqs[i]), 1) for i in cand_idx if valid[i]]

    tempo_curve = []
    frames_per_10s = int(round(10.0 * sr22 / hop))
    tempo_fn = getattr(librosa.feature, "tempo", None) or getattr(getattr(librosa.feature, "rhythm", None), "tempo", None)
    for i in range(0, len(onset_env), frames_per_10s):
        sl = onset_env[i : i + frames_per_10s]
        if len(sl) < 20 or tempo_fn is None:
            continue
        t_local = tempo_fn(onset_envelope=sl, sr=sr22, hop_length=hop)
        tempo_curve.append({
            "start_sec": round(i * hop / sr22, 1),
            "bpm": round(float(np.atleast_1d(t_local)[0]), 2),
        })

    key_info, drone_note, drone_hz, chroma_profile = estimate_key_and_drone(y22, sr22)

    onset_frames = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr22, hop_length=hop, backtrack=False)
    onset_times = librosa.frames_to_time(onset_frames, sr=sr22, hop_length=hop)
    onset_density_1s = [int(np.sum((onset_times >= s) & (onset_times < s + 1))) for s in range(len(rms_curve))]

    rms_arr = np.array(rms_curve)
    low_th = np.percentile(rms_arr, 30)
    high_th = np.percentile(rms_arr, 70)
    energy_1s = []
    for s in range(len(rms_curve)):
        r = rms_curve[s]
        od = onset_density_1s[s]
        if r <= low_th or (r < np.median(rms_arr) - 2.0 and od <= 2):
            lbl = "low"
        elif r >= high_th and od >= 3:
            lbl = "high"
        else:
            lbl = "mid"
        energy_1s.append(lbl)

    win100 = int(0.4 * sr)
    hop100 = int(0.1 * sr)
    rms100_t, rms100_db = [], []
    for idx in range(0, max(1, len(mono) - win100), hop100):
        seg = mono[idx : idx + win100]
        r = float(np.sqrt(np.mean(seg ** 2)))
        rms100_t.append(round((idx + win100 / 2) / sr, 2))
        rms100_db.append(round(20.0 * np.log10(max(r, 1e-9)), 2))

    dip_candidates = []
    if len(rms100_db) > 12:
        r100 = np.array(rms100_db)
        for k in range(5, len(r100) - 5):
            if r100[k] == np.min(r100[k - 5 : k + 6]) and r100[k] < -14.0:
                t_dip = rms100_t[k]
                if not dip_candidates or (t_dip - dip_candidates[-1]["time_sec"]) >= 4.0:
                    nearest_beat = min(beat_times, key=lambda b: abs(b - t_dip)) if beat_times else t_dip
                    snapped = nearest_beat if abs(nearest_beat - t_dip) <= 0.35 else t_dip
                    dip_candidates.append({"time_sec": round(snapped, 2), "rms_db": round(float(r100[k]), 2)})

    tail_db = rms_curve[-6:] if len(rms_curve) >= 6 else rms_curve
    tail_drop = tail_db[0] - tail_db[-1] if len(tail_db) >= 2 else 0.0
    if rms_curve[-1] < -35.0 and tail_drop > 10.0:
        ending_type = "fade"
    elif tail_drop > 4.0:
        ending_type = "cadence"
    else:
        ending_type = "hard_stop"

    quiet_1s = sorted(rms_curve)[: max(3, len(rms_curve) // 10)]
    noise_floor_db = round(float(np.mean(quiet_1s)), 2)
    centroid_hz = round(float(np.mean(librosa.feature.spectral_centroid(y=y22, sr=sr22))), 1)
    flatness = round(float(np.mean(librosa.feature.spectral_flatness(y=y22))), 4)
    room_character = "reverberant/spacious" if flatness < 0.015 else "balanced/warm"
    mean_onset = round(float(np.mean(onset_density_1s)), 2)

    res = {
        "track_id": track_id,
        "filename": os.path.basename(path),
        "path": path,
        "wav_path": wav_path,
        "duration_sec": round(duration, 3),
        "sample_rate": sr,
        "peak_dbfs": peak_db,
        "integrated_lufs": lufs,
        "leading_silence_sec": lead_sil,
        "trailing_silence_sec": trail_sil,
        "tempo_bpm": main_tempo,
        "tempo_candidates_bpm": tempo_candidates,
        "tempo_curve_10s": tempo_curve,
        "beat_times_sec": beat_times,
        "key_estimate": key_info,
        "drone_pitch": drone_note,
        "drone_hz": drone_hz,
        "chroma_mean": chroma_profile,
        "noise_floor_dbfs": noise_floor_db,
        "spectral_centroid_hz": centroid_hz,
        "spectral_flatness": flatness,
        "mean_onset_density": mean_onset,
        "room_character": room_character,
        "natural_ending": ending_type,
        "rms_curve_1s_db": rms_curve,
        "onset_density_1s": onset_density_1s,
        "energy_label_1s": energy_1s,
        "dip_candidates": dip_candidates,
    }
    print(
        f"[{track_id}] {res['filename']} | dur={res['duration_sec']}s | LUFS={lufs} | "
        f"BPM={main_tempo} | key={key_info['key']} (drone={drone_note} {drone_hz}Hz) | "
        f"end={ending_type} | {time.time() - t0:.1f}s",
        flush=True,
    )
    return res


def main():
    p = argparse.ArgumentParser(description="Analyze source audio tracks into analysis.json")
    p.add_argument("--input", nargs="+", required=True, help="Audio file paths and/or directories")
    p.add_argument("--output", required=True, help="Job output directory")
    p.add_argument("--sr", type=int, default=48000, help="Analysis sample rate (default: 48000)")
    args = p.parse_args()

    files = collect_audio_files(args.input)
    if not files:
        raise FileNotFoundError(f"No supported audio files found in: {args.input}")

    job_dir = os.path.abspath(args.output)
    wav_dir = os.path.join(job_dir, ".cache", "decoded_wav")
    os.makedirs(wav_dir, exist_ok=True)

    tracks = [analyze_track(f"T{i + 1}", fp, wav_dir, sample_rate=args.sr) for i, fp in enumerate(files)]
    out_json = os.path.join(job_dir, "analysis.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"tracks": tracks}, f, ensure_ascii=False, indent=2)
    print(f"Saved {out_json} ({len(tracks)} tracks)", flush=True)


if __name__ == "__main__":
    main()
