# Agent Auto-Setup & Onboarding Protocol

When a user pastes this repository URL into **Antigravity** (or any AI coding assistant) and asks to set it up or inspect it, follow this exact sequence autonomously:

## 1. Install Repository & Dependencies

1. Check if already inside a cloned `seamless-audio-studio` directory. If not:
   - Clone this repository cleanly into a workspace folder or a dedicated user tools directory (e.g., `./seamless-audio-studio` or `~/.local/share/seamless-audio-studio`) without modifying unrelated user projects.
2. Run prerequisite checks:
   - Verify `python` (`>= 3.9`).
   - Verify `ffmpeg` and `ffprobe` are on `PATH`. If missing, install using the OS package manager (`winget install Gyan.FFmpeg` on Windows, `brew install ffmpeg` on macOS, or `sudo apt-get install -y ffmpeg` on Debian/Ubuntu) or guide the user clearly if elevated permissions are required.
3. Run the bundled setup and verification script from the repository root:
   ```bash
   python scripts/setup.py --install-deps --install-skill --verify
   ```
   - This installs Python packages (`numpy`, `scipy`, `soundfile`, `librosa`, `pyloudnorm`, `Pillow`, `opencv-python`), installs the `seamless-audio-studio` skill globally (`~/.agents/skills/seamless-audio-studio/` and `~/.gemini/antigravity/skills/seamless-audio-studio/`), and runs an end-to-end synthetic audio+image pipeline verification (`SETUP_VERIFICATION_PASSED`).

## 2. Mandatory Post-Setup Capability Summary

Immediately after `SETUP_VERIFICATION_PASSED` succeeds, reply to the user (matching the user's preferred language) with:

1. Confirmation that `seamless-audio-studio` setup, FFmpeg checks, Python packages, and synthetic end-to-end verification all passed.
2. A clear list of **everything the user can now create**:
   - **Long-Form Seamless Audio Mixes (30 min, 1 hr, 2 hr+)**: Combine 2–5+ short devotional songs, kirtans, bhajans, or meditation tracks into one continuous session following a natural energy arc (*Opening -> Build -> Peak -> Cooldown -> Outro*) with zero gaps, clicks, or abrupt jumps.
   - **Deep Musical Analysis**: Automatically detect BPM, 10s tempo curves, musical key, drone root pitch (`Hz`), phrase boundaries, loudness (`LUFS`), and noise floor.
   - **Professional Transitions & Mastering**: Beat/onset-aligned equal-power crossfades, ±5% formant-preserved tempo ramping, auto-tuned tanpura/ambient drone bridges for crisp vocal entries, two-pass `-14 LUFS` YouTube loudness mastering, stereo AAC `256k` encoding, automated Seam QA metrics, and 20-second audition clips.
   - **Devotional Ambient 16:9 Videos**: Ultra-fast periodic Ken Burns zoom breathing, warm golden aura, subtle light motes, and multi-photo crossfades stream-copied to long durations.
   - **Beat-Reactive Music Visualizer Videos (16:9 YouTube & 9:16 Shorts/Reels, up to 60 FPS)**:
     - *Scenic Spectrum Mode*: Preserves full widescreen artwork/typography cleanly while adding 20–150 Hz bass zoom pulse, bass-accelerated golden embers, and a 78%-smoothed glowing 40–4,000 Hz audio spectrum.
     - *Circle Spectrum Mode*: Darkened/blurred bass-shaking background + pulsing circular center thumbnail (100%–112%) + 360° circular spectrum ring matched to image colors.
   - **YouTube Chapters & Metadata**: Generate seekbar-ready `chapters.txt` and SEO titles, descriptions, hashtags, and tags in English, Bengali, Hindi, or any language on request.
3. Give the user 3–4 short, copy-ready example prompts showing how to start right away with their audio folder and artwork.
