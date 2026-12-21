#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Zero-Friction Cross-Platform Setup, Skill Installer & End-to-End Verification Script.
Run by users or Antigravity agents after cloning the repository:
  python scripts/setup.py --install-skill --verify
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKILL_SRC = os.path.join(REPO_ROOT, ".agents", "skills", "seamless-audio-studio")


def check_binary(name):
    return shutil.which(name)


def install_requirements():
    req_file = os.path.join(REPO_ROOT, "requirements.txt")
    cmd = [sys.executable, "-m", "pip", "install", "-r", req_file]
    res = subprocess.run(cmd)
    if res.returncode != 0:
        # Retry with --break-system-packages for externally-managed Linux/macOS Python
        subprocess.run(cmd + ["--break-system-packages"], check=True)


def check_python_deps():
    missing = []
    for mod in ("numpy", "scipy", "soundfile", "librosa", "pyloudnorm", "PIL", "cv2"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    return missing


def install_skill(target_dir=None):
    if not os.path.isdir(SKILL_SRC):
        raise FileNotFoundError(f"Skill directory not found: {SKILL_SRC}")

    destinations = [
        os.path.join(os.path.expanduser("~"), ".agents", "skills", "seamless-audio-studio"),
        os.path.join(os.path.expanduser("~"), ".gemini", "antigravity", "skills", "seamless-audio-studio"),
    ]
    if target_dir:
        destinations.append(os.path.join(os.path.abspath(target_dir), ".agents", "skills", "seamless-audio-studio"))

    # Copy skill + portable scripts into each skill folder so scripts work from anywhere
    scripts_src = os.path.join(REPO_ROOT, "scripts")
    installed_paths = []
    for dst in destinations:
        os.makedirs(dst, exist_ok=True)
        shutil.copy2(os.path.join(SKILL_SRC, "SKILL.md"), os.path.join(dst, "SKILL.md"))
        dst_scripts = os.path.join(dst, "scripts")
        os.makedirs(dst_scripts, exist_ok=True)
        for fn in ("analyze_tracks.py", "build_session.py", "render_video.py", "setup.py"):
            shutil.copy2(os.path.join(scripts_src, fn), os.path.join(dst_scripts, fn))
        installed_paths.append(dst)
    return installed_paths


def run_synthetic_verification():
    """Run an end-to-end synthetic audio+image pipeline smoke test (analyze -> build -> render)."""
    import soundfile as sf
    from PIL import Image, ImageDraw

    print("Running synthetic end-to-end verification...", flush=True)
    with tempfile.TemporaryDirectory(prefix="studio_verify_") as tmp:
        src_dir = os.path.join(tmp, "inputs")
        job_dir = os.path.join(tmp, "job")
        os.makedirs(src_dir, exist_ok=True)

        sr = 44100
        dur = 7.0
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        # Generate two clean musical synth tracks (100 BPM pulse + soft harmonics)
        beat_env = 0.5 + 0.5 * np.sin(2.0 * np.pi * (100.0 / 60.0) * t) ** 8
        sig1 = (0.18 * np.sin(2 * np.pi * 261.63 * t) + 0.12 * np.sin(2 * np.pi * 392.00 * t) * beat_env).astype(np.float32)
        sig2 = (0.18 * np.sin(2 * np.pi * 293.66 * t) + 0.14 * np.sin(2 * np.pi * 440.00 * t) * beat_env).astype(np.float32)
        sf.write(os.path.join(src_dir, "track_a.wav"), np.column_stack([sig1, sig1]), sr)
        sf.write(os.path.join(src_dir, "track_b.wav"), np.column_stack([sig2, sig2]), sr)

        img = Image.new("RGB", (1280, 720), (35, 22, 16))
        draw = ImageDraw.Draw(img)
        draw.ellipse([440, 160, 840, 560], fill=(212, 160, 58))
        img_path = os.path.join(tmp, "artwork.png")
        img.save(img_path)

        scripts = os.path.join(REPO_ROOT, "scripts")
        subprocess.run([sys.executable, os.path.join(scripts, "analyze_tracks.py"), "--input", src_dir, "--output", job_dir], check=True)
        subprocess.run([sys.executable, os.path.join(scripts, "build_session.py"), "--analysis", os.path.join(job_dir, "analysis.json"), "--output", job_dir, "--target-sec", "16"], check=True)

        master_m4a = os.path.join(job_dir, "master_audio.m4a")
        out_amb = os.path.join(job_dir, "out_ambient.mp4")
        out_spec = os.path.join(job_dir, "out_spectrum.mp4")
        out_circ = os.path.join(job_dir, "out_circle.mp4")

        subprocess.run([sys.executable, os.path.join(scripts, "render_video.py"), "--audio", master_m4a, "--image", img_path, "--output", out_amb, "--style", "ambient", "--fps", "24", "--max-sec", "6"], check=True)
        subprocess.run([sys.executable, os.path.join(scripts, "render_video.py"), "--audio", master_m4a, "--image", img_path, "--output", out_spec, "--style", "scenic-spectrum", "--fps", "24", "--max-sec", "4", "--workers", "1"], check=True)
        subprocess.run([sys.executable, os.path.join(scripts, "render_video.py"), "--audio", master_m4a, "--image", img_path, "--output", out_circ, "--style", "circle-spectrum", "--fps", "24", "--max-sec", "4", "--workers", "1"], check=True)

        for vid in (out_amb, out_spec, out_circ):
            dur_v = float(subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", vid],
                text=True
            ).strip())
            if dur_v < 3.5:
                raise RuntimeError(f"Unexpected short render output ({dur_v}s): {vid}")
    print("SETUP_VERIFICATION_PASSED", flush=True)


def main():
    p = argparse.ArgumentParser(description="Setup and verify Seamless Audio Studio")
    p.add_argument("--install-deps", action="store_true", help="Install Python packages from requirements.txt")
    p.add_argument("--install-skill", action="store_true", help="Install Antigravity skill globally (~/.agents/skills)")
    p.add_argument("--workspace-dir", default=None, help="Optional project workspace to also copy the skill into")
    p.add_argument("--verify", action="store_true", help="Run full synthetic pipeline smoke test")
    args = p.parse_args()

    print(f"Python: {sys.version.split()[0]}", flush=True)
    for tool in ("ffmpeg", "ffprobe"):
        path = check_binary(tool)
        if not path:
            raise RuntimeError(
                f"Missing required binary '{tool}' on PATH. Install FFmpeg first:\n"
                "  Windows: winget install Gyan.FFmpeg\n"
                "  macOS:   brew install ffmpeg\n"
                "  Linux:   sudo apt install ffmpeg"
            )
        print(f"Found {tool}: {path}", flush=True)

    rb = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True)
    print(f"FFmpeg rubberband filter: {'available' if 'rubberband' in (rb.stdout + rb.stderr) else 'missing (will use atempo fallback)'}", flush=True)

    missing = check_python_deps()
    if missing or args.install_deps:
        print(f"Installing Python dependencies ({missing or 'all'})...", flush=True)
        install_requirements()
        missing = check_python_deps()
        if missing:
            raise RuntimeError(f"Python dependencies still missing after pip install: {missing}")
    print("Python dependencies: OK", flush=True)

    if args.install_skill:
        paths = install_skill(target_dir=args.workspace_dir)
        for pth in paths:
            print(f"Installed skill -> {pth}", flush=True)

    if args.verify:
        run_synthetic_verification()


if __name__ == "__main__":
    main()
