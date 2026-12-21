---
name: "seamless-audio-studio"
description: Build long-form devotional, kirtan, bhajan, meditation, or ambient music sessions (30 min to 2+ hours) and beat-reactive music visualizer videos from user-supplied tracks and artwork. Handles deep acoustic analysis (BPM, tempo curves, key, drone root, phrase dips), seamless onset-aligned beat crossfades and auto-tuned tanpura/ambient bridges, two-pass -14 LUFS mastering, automated Seam QA with 20s previews, calm devotional loops, and 16:9 / 9:16 60fps audio spectrum videos. Use whenever the user asks to extend, blend, master, or render long devotional audio mixes, continuous kirtan videos, or beat-reactive spectrum visualizers.
---

# Seamless Audio Studio (Python + FFmpeg)

Turn 2-5 short tracks (or 1-4 min clips) into one continuous long-form audio session (30 min, 1 hr, 2 hr+) with seamless transitions, broadcast mastering, and either calm devotional visuals or a beat-reactive audio spectrum video.

The user supplies fresh audio, images, and optional lyrics every time. Never hardcode filenames, keys, tempos, timestamps, or durations from any earlier project. Reply to the user in the language they use; keep code, filenames, and logs in English.

## Core Design Principles

1. **One job = one fresh isolated folder** (e.g., `jobs/<date>_<slug>/`). Never mix inputs, plans, caches, or lyrics from an earlier job unless the user explicitly asks.
2. **Real session energy arc** (for devotional/kirtan & long-form mixes):
   - **Opening / Vandana (5-10%)**: Spacious entry, gentle tempo (`~0.97x`), establishes tonic/drone.
   - **Build (35-40%)**: Call-and-response / steady progression (`0.985x -> 1.02x`).
   - **Peak / Dhun (35-40%)**: Full ensemble fervor (`1.015x -> 1.045x -> 1.015x`), varied section cuts.
   - **Cooldown & Outro (10-15%)**: Unhurried deceleration back to cadence or smooth 8-12s fade-out.
3. **Never stretch voices/instruments past ±5–6% (`[0.95, 1.05]`).** Use onset-aligned equal-power (`qsin`) crossfades when tempos/keys match; use a **breath + auto-tuned tanpura/ambient drone bridge** when a track opens on crisp 0.00s vocals or keys/tempos differ so first words never clip.
4. **Never promise "perfect" without measuring.** Always generate Seam QA metrics + 20-second seam preview WAVs and highlight the highest-risk seams for review.
5. **Respect repetition & copyright honesty:** When creating a 30–120 min session from ~3–10 minutes of unique recordings, tell the user honestly how much repetition occurs and remind them briefly to use audio/images they own rights to (and keep YouTube repetitive-content guidelines in mind).

---

## Bundled Scripts

Locate scripts inside `scripts/` next to this `SKILL.md` (or in the cloned `seamless-audio-studio/scripts/` repository):

1. `scripts/analyze_tracks.py`:
   ```bash
   python scripts/analyze_tracks.py --input "<folder_or_files>" --output "<job_dir>"
   ```
   Produces `<job_dir>/analysis.json` with duration, LUFS, peak dBFS, 1s RMS curve, tempo BPM + top candidates, 10s tempo curve, beat grid, key + drone root (`drone_hz`), energy labels (`low`/`mid`/`high`), phrase-dip candidates, natural ending type, and noise floor.

2. `scripts/build_session.py`:
   ```bash
   python scripts/build_session.py --analysis "<job_dir>/analysis.json" --output "<job_dir>" --target-min 30 --lufs -14.0
   ```
   - Automatically builds an energy-paced multi-phase timeline (or loads custom `--plan <plan.json>`).
   - Uses FFmpeg `rubberband` (formant-preserved) if compiled in FFmpeg, falling back cleanly to `atempo`.
   - Applies DC removal, 8 ms micro-fades, onset-aligned crossfades, auto-tuned drone bridges, two-pass `loudnorm` mastering, and AAC 256k 48 kHz stereo output (`<job_dir>/master_audio.m4a`).
   - Outputs `plan.json`, `seam_qa.json`, `chapters.txt`, and 20s `seam_previews/seam_XX.wav`. Use `--dry-qa` first when iterating quickly on seams.

3. `scripts/render_video.py`:
   - **Ambient Devotional Loop (`--style ambient`)**: Ultra-fast periodic Ken Burns zoom breath + gentle aura & drifting dawn motes (plus crossfades if multiple `--image` files are passed), stream-copied to full audio length in seconds/minutes:
     ```bash
     python scripts/render_video.py --audio "<job_dir>/master_audio.m4a" --image "<img1>" --output "<job_dir>/final_video.mp4" --style ambient --fps 24
     ```
   - **Scenic Beat-Reactive Spectrum (`--style scenic-spectrum`)**: Preserves crisp full-screen widescreen artwork (text/titles/subjects remain uncropped!), adds subtle 20–150 Hz bass optical zoom pulse + accelerated embers, and renders a glowing symmetric 40–4,000 Hz audio spectrum (`78%` temporal smoothing) cleanly over `--spectrum-pos bottom-center|bottom-left|bottom-right` at up to 60 FPS:
     ```bash
     python scripts/render_video.py --audio "<job_dir>/master_audio.m4a" --image "<img>" --output "<job_dir>/final_video.mp4" --style scenic-spectrum --spectrum-pos bottom-center --fps 60 --workers 2
     ```
   - **Circular Beat-Reactive Visualizer (`--style circle-spectrum`)**: Blurred/vignetted bass-shaking background + crisp circular-cropped center thumbnail pulsing 100%–112% on beats + glowing 360° circular 40–4,000 Hz spectrum ring matched to dominant image colors + embers (16:9 or `--aspect 9:16` Shorts):
     ```bash
     python scripts/render_video.py --audio "<job_dir>/master_audio.m4a" --image "<img>" --output "<job_dir>/final_video.mp4" --style circle-spectrum --aspect 16:9 --fps 60 --workers 2
     ```
   - Use `--preview-frame --preview-time <sec> --output preview.png` before full renders so placement and visual balance can be inspected first.

---

## Standard Workflow

1. **Inspect inputs:** Probe user files with `ffprobe` (duration, codec, sample rate, resolution). Ask briefly only if critical target specs (duration, audio-only vs video, 16:9 vs 9:16) are missing.
2. **Analyze tracks:** Run `scripts/analyze_tracks.py`.
3. **Assemble, Seam QA, & Master Audio:** Run `scripts/build_session.py`. Inspect `seam_qa.json` and preview top risky `seam_previews/*.wav` clips directly before declaring audio done.
4. **Render Video (when video is requested):**
   - For widescreen artwork with existing typography/subjects, recommend `--style scenic-spectrum` or `--style ambient` so titles and faces/deities are never sliced off.
   - For square cover art or dedicated beat-visualizer videos, use `--style circle-spectrum`.
   - Always render one `--preview-frame` PNG first, inspect it visually, then render the full MP4.
5. **Verify Final MP4:**
   - Check `ffprobe` (duration within 1s of target, 1 video + 1 AAC audio stream, `+faststart`).
   - Run `ffmpeg -i final.mp4 -vn -af "ebur128=peak=true,silencedetect=n=-55dB:d=1.5" -f null -` to confirm `-14 LUFS`, true peak `<= -1.0 dBTP`, and zero mid-track silent gaps.
   - Extract 4–5 key frames (start, midpoint/concat boundary, peak beat, end) and inspect them visually.
6. **YouTube Chapters & Metadata (ONLY when asked):**
   - Summarize `chapters.txt` phase milestones starting at `00:00`.
   - Never invent artist names, lyrics, or channel links; ask the user or use their own provided channel template.
7. **Cleanup:** Delete heavy temporary WAV caches in `.cache/` once verified while leaving deliverables and user source files intact.
