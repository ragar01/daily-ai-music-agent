# Daily Music Agent

A fully **local** daily AI-music pipeline in Docker. Every day it:

1. Picks a random genre (rock, country, rap, blues, jazz, punk, metal, folk…)
2. Asks a local LLM (Ollama) to write an original song title, style prompt, structured lyrics, and a cover-art prompt
3. Generates the full song with **sung vocals** via [ACE-Step 1.5](https://github.com/ACE-Step/ACE-Step-1.5) (open-source, MIT license)
4. Generates cover art locally with SD-Turbo on your GPU
5. Saves everything date-stamped and rebuilds a dark **Daily Music** archive page (`site/index.html`) with an audio player, cover art, and lyrics per song

No cloud APIs. No API keys. No subscriptions.

## Architecture

```
┌─────────────┐   lyrics/title    ┌──────────────┐
│   ollama    │◄──────────────────┤              │
│ (qwen2.5:7b)│                   │    agent     │──► site/songs/*.mp3 + *.json
└─────────────┘                   │ (one run     │──► site/covers/*.png
┌─────────────┐   /release_task   │  per day)    │──► site/index.html (rebuilt)
│  ace-step   │◄──────────────────┤              │
│ (1.5 turbo) │   /query_result   └──────────────┘
└─────────────┘   /v1/audio            ▲
      │                                │ SD-Turbo (diffusers)
      │ GPU                            │ cover art, local GPU
```

- **acestep** — built from the official `ACE-Step/ACE-Step-1.5` repo, run in `api` mode (REST on :8001; the repo publishes no prebuilt image, so it builds from source like the official compose does). Runs persistently so models stay warm.
- **ollama** — official `ollama/ollama` image; writes lyrics/titles. Runs persistently.
- **agent** — small custom image (`agent/Dockerfile`); runs `agent/daily_song.py` **once** per invocation and exits. The scheduler calls `docker compose run --rm agent` daily.

## Prerequisites

- **GPU:** NVIDIA card with 12 GB+ VRAM (tested target: RTX 4070 12 GB). See "Why 12 GB is enough" below.
- **Windows:** Docker Desktop (WSL2 backend — GPU passthrough works out of the box on recent releases).
- **Linux:** Docker Engine + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) (`nvidia-ctk`), then restart Docker.
- ~25 GB free disk for first-run downloads (models + images), ~1 GB/year of songs after that.
- Internet for the first run only (model downloads). Daily runs work offline.

## Quick start

```bash
cd daily-music-agent

# 1. Optional: tune settings
cp .env.example .env   # then edit if you like

# 2. Start the persistent services (pulls images, downloads models on first run)
docker compose up -d --build

# 3. Watch the first-run model download + load
docker compose logs -f acestep   # wait until the API is healthy

# 4. Make a test song right now
docker compose run --rm agent

# 5. Open the archive page
#    Windows: open site\index.html in a browser
#    Linux:   xdg-open site/index.html
#    or serve it:  python3 -m http.server --directory site 8080
```

### First-run downloads (approximate)

| What | Size (approx) |
|---|---|
| ACE-Step 1.5 DiT 2B turbo weights | ~5 GB |
| ACE-Step 5Hz LM 0.6B weights | ~1.5 GB |
| SD-Turbo (cover art) | ~4 GB |
| Ollama `qwen2.5:7b` | ~4.7 GB |
| Docker images (acestep CUDA+torch, ollama, agent build) | ~10-14 GB |
| **Total, first run** | **~25 GB** |

Models auto-download into the mounted `./checkpoints` and Docker volumes, so this happens once. Afterwards `docker compose up -d` starts in under a minute or two (model load into VRAM).

### Generation speed (RTX 4070 12 GB, estimates)

- Song (turbo, 8 steps): well under a minute — ACE-Step 1.5 does a full song in under 10 s on an RTX 3090, and the 4070 is in the same class
- Lyrics + title (Ollama 7B): seconds
- Cover art (SD-Turbo, 2 steps): ~5-15 s
- **Typical daily run: 1-3 minutes** once services are warm

## Scheduling the daily run

Keep `acestep` and `ollama` running (`docker compose up -d`, they restart with the machine unless you stop them), then trigger the agent once a day.

**Windows — Task Scheduler**

1. Open Task Scheduler → Create Basic Task → name it "Daily Music Agent", trigger **Daily**, pick your morning time.
2. Action: **Start a program** — program `C:\Windows\System32\cmd.exe`, arguments:
   ```
   /c cd /d C:\path\to\daily-music-agent && docker compose run --rm agent
   ```
3. Tick "Run whether user is logged on or not" if you want it to run while you're away. Docker Desktop must be running.

**Linux — cron**

```cron
0 8 * * * cd /home/ray/daily-music-agent && /usr/bin/docker compose run --rm agent >> /home/ray/daily-music-agent/agent.log 2>&1
```

This runs every day at 08:00. Adjust the path and time to taste.

## Where files land

```
site/
  index.html          # the archive page (rebuilt every run)
  songs/
    2026-10-08_dirt-road-lullaby.mp3
    2026-10-08_dirt-road-lullaby.json   # title, genre, date, lyrics, paths
  covers/
    2026-10-08_dirt-road-lullaby.png
```

## Configuration

All tunables live in `.env` (see `.env.example`): genre pool, song duration (10-600 s), inference steps, audio format, cover-art model, site title, timeouts. The agent avoids repeating yesterday's genre.

Want smarter (slower) songs? Set `THINKING=true` and/or `ACESTEP_LM_MODEL_PATH=acestep-5Hz-lm-1.7B`. Want max quality and have the VRAM headroom? Try `ACESTEP_CONFIG_PATH=acestep-v15-xl-turbo` — the 4B XL turbo needs ≥12 GB VRAM **with CPU offload + INT8 quantization**, so it's tight on a 4070 and not the default.

## Why 12 GB VRAM is enough

ACE-Step's own docs tier the 2B turbo/sft models at **8-16 GB VRAM** with the 0.6B LM planner for 8-12 GB cards — the RTX 4070 12 GB sits right in that band. The 2B DiT weights are ~4.7 GB; the memory-optimization update to ACE-Step also brought max VRAM down to 8 GB for the v1 line. SD-Turbo (cover art) is ~4 GB in fp16 and runs *after* the song finishes, so the two never compete for VRAM at the same instant. Ollama's 7B model spills to system RAM (you have 32 GB) if the GPU is busy.

## Troubleshooting

- **`/release_task` connection refused** — the acestep container is still loading models (first start takes several minutes). Check `docker compose logs acestep`, wait for `/health` to pass.
- **CUDA out of memory during cover art** — rare (runs after music finishes), but if it happens: `docker compose stop acestep ollama` before the agent run, then `docker compose start` afterwards. Or drop `COVER_STEPS` to 1.
- **Ollama model pull is slow** — one-time ~4.7 GB download; the agent pulls it automatically on first run.
- **Port already in use (8001/11434)** — set `ACESTEP_PORT` / `OLLAMA_PORT` in `.env` to free ports.
- **acestep build takes a long time** — expected; it's compiling the official ACE-Step-1.5 image from source (~10-14 GB). One-time.
- **Build context can't reach GitHub** — make sure your host has internet access; Docker needs to clone the repo. If your network blocks it, clone `https://github.com/ACE-Step/ACE-Step-1.5.git` yourself and point `build.context` at the local folder.
- **Song has no vocals / instrumental** — check the lyrics actually made it into the task (agent logs print the title/genre). Very short durations (<30 s) sometimes come out instrumental; raise `SONG_DURATION`.

## Open questions / things to verify on your machine

- Verified 2026-10-08 against the live repo: ACE-Step publishes **no prebuilt Docker image** (neither repo documents one; both ship `docker-compose.yml` that builds from source), so the compose now builds from `github.com/ACE-Step/ACE-Step-1.5` by default. The repo's entrypoint honors the `ACESTEP_MODE=api` / `ACESTEP_API_PORT=8001` env vars, and the API endpoints (`/release_task`, `/query_result`, `/v1/audio`, `/health`) match the official `docs/en/API.md` exactly.
- Model download sizes above are approximations from the official docs (2B ≈ 4.7 GB weights; XL ≈ 9 GB).
- I have not run the song-generation API end-to-end here (no GPU in this environment); the request/response flow follows the official `docs/en/API.md` exactly (`POST /release_task` → `POST /query_result` → `GET /v1/audio?path=...`).
