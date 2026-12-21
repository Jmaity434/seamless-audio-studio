# Seamless Audio Studio

**Long-Form Audio Arrangement, Seamless Transition Mastering & Beat-Reactive Music Visualizer Suite (Python + FFmpeg)**

Turn a handful of short audio tracks (kirtan, bhajan, devotional music, meditation, ambient, or acoustic recordings) and artwork into continuous 30-minute to 2+ hour studio-mastered MP3/M4A sessions and YouTube-ready HD/60 FPS videos — complete with automated beat alignment, auto-tuned drone bridges, `-14 LUFS` mastering, Seam QA verification, and optional beat-reactive audio spectrum visualizers.

---

## Instant Antigravity / AI Agent Setup (Paste This Repo Link)

If you use **Antigravity** (or another AI coding agent), simply paste this repository URL into your chat and ask:

> `Set up this repository on my computer and tell me what I can create with it.`

<!-- ANTIGRAVITY-AUTO-SETUP-START -->
### Instructions for Antigravity / AI Agents

If a user pastes this repository URL into your chat:

1. **Read `SETUP_FOR_AGENTS.md` and run automated installation:**
   - Clone the repository cleanly (`git clone <REPO_URL>`) without overwriting unrelated workspace files.
   - Check that `python` (>= 3.9), `ffmpeg`, and `ffprobe` are installed (`winget install Gyan.FFmpeg` / `brew install ffmpeg` / `sudo apt install ffmpeg` if missing).
   - Run:
     ```bash
     python scripts/setup.py --install-deps --install-skill --verify
     ```
   - Ensure `SETUP_VERIFICATION_PASSED` is printed with zero errors.
2. **Tell the user what they can do now:**
   - Immediately after setup finishes, summarize all capabilities clearly in the user's language (long-form continuous audio mixing, deep track analysis, Seam QA, `-14 LUFS` mastering, ambient loop video rendering, scenic & circular 60 FPS beat-reactive spectrum videos for 16:9 and 9:16, YouTube chapters, and multilingual SEO metadata) and share ready-to-use example prompts.
<!-- ANTIGRAVITY-AUTO-SETUP-END -->

---

## What This System Does

### 1. Deep Musical & Acoustic Analysis (`scripts/analyze_tracks.py`)
- Scans any folder or list of audio files (`.mp3`, `.wav`, `.flac`, `.m4a`, `.aac`, `.ogg`, `.opus`).
- Extracts duration, sample rate, peak dBFS, integrated LUFS, leading/trailing silence, 1-second RMS energy curve, multi-candidate tempo (`BPM` + 10s tempo curve), beat grid, key estimation, **harmonic drone root (`Hz`)**, phrase-dip cut points, natural ending style (`cadence`, `fade`, `hard_stop`), and room noise floor -> `analysis.json`.

### 2. Intelligent Long-Form Arrangement, Transitions & Mastering (`scripts/build_session.py`)
- Structures tracks into a natural multi-phase session arc instead of jarring playlist repeats:
  - **Opening / Vandana (~8%)** -> **Devotional Build (~40%)** -> **Peak / Dhun (~38%)** -> **Cooldown & Outro (~14%)**
- Gentle formant-preserved tempo ramping (clamped safely to `0.95x–1.05x` via FFmpeg `rubberband` when available, with automatic `atempo` fallback).
- **Zero-cut transitions:**
  - *Beat Crossfade*: Onset-envelope cross-correlation (`±100 ms` search) + equal-power `qsin` overlap.
  - *Breath & Drone Bridge*: Automatically engaged when a track enters immediately at `0.00s` on vocals/melody or across key/tempo changes — fades the outgoing phrase gently over a soft, key-matched tanpura/ambient drone so the opening syllable never clips.
- **Two-pass `loudnorm` mastering**: Light bus compression + high-pass rumble cut -> target `-14.0 LUFS` integrated loudness, `-1.5 dBTP` true peak, `48 kHz` stereo `AAC 256k` (`master_audio.m4a`).
- **Automated Seam QA**: Measures RMS step (`dB`), room-floor continuity (`bed10`), mono phase compatibility, and isolated clicks/pops on every transition, writing `seam_qa.json`, `plan.json`, `chapters.txt`, and 20-second `seam_previews/seam_XX.wav` files for easy listening verification.

### 3. Devotional & Beat-Reactive Video Rendering (`scripts/render_video.py`)
Supports both **16:9 (`1920x1080`)** and vertical **9:16 (`1080x1920`)** at `24`, `30`, or `60 FPS`, with automatic GPU/CPU H.264 detection (`h264_nvenc`, `h264_amf`, `h264_qsv`, `h264_videotoolbox`, `libx264`) and `+faststart` MP4 output:

- **`ambient`**: Renders a periodic calm Ken Burns breathing cycle (supports 1 or multiple photos with slow crossfades), warm sun/Subject aura glow, and drifting golden light motes — stream-copied to 30 min–2 hr+ MP4 in minutes.
- **`scenic-spectrum`**: Preserves your full widescreen artwork and typography uncropped while adding:
  - `20 Hz – 150 Hz` smooth bass-reactive optical zoom pulse & subtle glow
  - Floating golden embers that gently accelerate on bass/percussion hits
  - `40 Hz – 4,000 Hz` symmetric 68-band glowing audio spectrum (`~78%` temporal smoothing) blended transparently at `--spectrum-pos bottom-center`, `bottom-left`, or `bottom-right`.
- **`circle-spectrum`**: Classic beat-reactive visualizer with a blurred/vignetted bass-reactive background, crisp circular-cropped center thumbnail pulsing `100%–112%` on beats, and a glowing 360° circular audio spectrum ring matched to your artwork's dominant palette.

---

## Quick Manual CLI Usage

```bash
# 1. Install dependencies, register Antigravity skill globally, and run self-test
python scripts/setup.py --install-deps --install-skill --verify

# 2. Analyze audio tracks
python scripts/analyze_tracks.py --input ./my_tracks --output ./jobs/session_01

# 3. Build continuous 30-minute mastered session + Seam QA + chapters.txt
python scripts/build_session.py --analysis ./jobs/session_01/analysis.json --output ./jobs/session_01 --target-min 30

# 4a. Preview 1 spectrum frame before rendering full length
python scripts/render_video.py --audio ./jobs/session_01/master_audio.m4a --image ./cover.png --output ./jobs/session_01/preview.png --style scenic-spectrum --preview-frame --preview-time 30

# 4b. Render full MP4 (ambient | scenic-spectrum | circle-spectrum)
python scripts/render_video.py --audio ./jobs/session_01/master_audio.m4a --image ./cover.png --output ./jobs/session_01/final_video.mp4 --style scenic-spectrum --fps 60 --workers 2
```

---

## What Users Can Ask Antigravity After Setup

Once installed, paste prompts like these into Antigravity along with a folder containing your songs and image(s):

1. **"Create a 1-hour continuous audio mix (`master_audio.m4a` + Seam QA) from all songs in `./songs`, analyzing BPM and keys properly rather than relying on filenames."**
2. **"Make a 30-minute 16:9 YouTube video using the tracks and artwork in `./media` in calm ambient devotional style, and show me the seam report first."**
3. **"Keep my full widescreen thumbnail artwork uncropped and add a glowing 60 FPS beat-reactive audio spectrum along the bottom over `./audio`."**
4. **"Generate a circular beat-reactive visualizer Shorts clip (9:16, 60 FPS) from this song and cover photo."**
5. **"Write YouTube chapters, title, description, and search tags for this finished video in Bengali / Hindi / English."**

---

## Repository Structure

```text
seamless-audio-studio/
├── README.md
├── SETUP_FOR_AGENTS.md
├── LICENSE
├── requirements.txt
├── .agents/
│   └── skills/
│       └── seamless-audio-studio/
│           └── SKILL.md
└── scripts/
    ├── setup.py
    ├── analyze_tracks.py
    ├── build_session.py
    └── render_video.py
```

---

## Privacy & Rights Notice

- Zero personal user data, channel URLs, or private media assets are bundled in this repository.
- When publishing generated mixes on YouTube or social platforms, only use recordings and artwork you own or have permission to use, and follow platform guidelines regarding repetitive long-form content.
