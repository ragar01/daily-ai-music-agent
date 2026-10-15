#!/usr/bin/env python3
"""
Daily AI Music Agent
====================
Runs once per day (via Task Scheduler / cron calling
`docker compose run --rm agent`):

1. Picks a random genre from GENRES (avoids repeating yesterday's).
2. Asks the local Ollama LLM for a song title, style prompt, structured
   lyrics ([verse]/[chorus]/[bridge]) and a cover-art prompt.
3. Submits a generation task to the local ACE-Step 1.5 API server
   (POST /release_task) and polls POST /query_result until done.
4. Downloads the finished song via GET /v1/audio?path=...
5. Generates cover art locally with SD-Turbo (diffusers) on the GPU.
6. Saves audio + cover + metadata JSON, then rebuilds the static
   archive page at /site/index.html.

Everything runs locally in Docker. No cloud APIs, no keys.

Config comes from environment variables (see ../.env.example).
"""

import datetime
import html
import json
import os
import random
import re
import sys
import time

import requests

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def env(name, default=""):
    return os.environ.get(name, default)


def env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def env_float(name, default):
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def env_bool(name, default=False):
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


ACESTEP_API_URL = env("ACESTEP_API_URL", "http://acestep:8001").rstrip("/")
OLLAMA_URL = env("OLLAMA_URL", "http://ollama:11434").rstrip("/")
OLLAMA_MODEL = env("OLLAMA_MODEL", "qwen2.5:7b")
GENRES = [g.strip() for g in env(
    "GENRES",
    "rock,country,rap,blues,jazz,punk,heavy metal,folk,indie pop,synthwave",
).split(",") if g.strip()]
SONG_DURATION = env_float("SONG_DURATION", 150)          # seconds (10-600)
INFERENCE_STEPS = env_int("INFERENCE_STEPS", 8)          # turbo: 1-20, 8 recommended
AUDIO_FORMAT = env("AUDIO_FORMAT", "mp3")               # flac, mp3, opus, aac, wav, wav32
THINKING = env_bool("THINKING", False)                  # use 5Hz LM audio codes (slower)
USE_COT = env_bool("USE_COT", True)                     # let LM fill bpm/key/duration
VOCAL_LANGUAGE = env("VOCAL_LANGUAGE", "en")
COVER_MODEL = env("COVER_MODEL", "stabilityai/sd-turbo")
COVER_STEPS = env_int("COVER_STEPS", 2)                 # SD-Turbo: 1-4 steps
SITE_DIR = env("SITE_DIR", "/site")
SITE_TITLE = env("SITE_TITLE", "Daily Music")
WAIT_TIMEOUT = env_int("WAIT_TIMEOUT", 600)             # secs to wait for services
TASK_TIMEOUT = env_int("TASK_TIMEOUT", 1800)            # secs to wait for a song


def log(msg):
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Service readiness
# ---------------------------------------------------------------------------

def wait_for(url, name, timeout):
    """Block until an HTTP endpoint responds 200, or raise after timeout."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = requests.get(url, timeout=10)
            if r.status_code == 200:
                log(f"{name} is ready.")
                return
        except requests.RequestException:
            pass
        time.sleep(5)
    raise RuntimeError(f"{name} did not become ready at {url} within {timeout}s")


def ensure_ollama_model():
    """Pull the Ollama model if it is not already present locally."""
    try:
        tags = requests.get(f"{OLLAMA_URL}/api/tags", timeout=30).json()
        have = [m.get("name", "") for m in tags.get("models", [])]
        if any(h == OLLAMA_MODEL or h.startswith(OLLAMA_MODEL + ":") for h in have):
            log(f"Ollama model '{OLLAMA_MODEL}' already present.")
            return
    except requests.RequestException as e:
        raise RuntimeError(f"Could not reach Ollama at {OLLAMA_URL}: {e}")
    log(f"Pulling Ollama model '{OLLAMA_MODEL}' (one-time download, ~4-5 GB)...")
    r = requests.post(f"{OLLAMA_URL}/api/pull",
                      json={"name": OLLAMA_MODEL, "stream": False}, timeout=3600)
    r.raise_for_status()
    log("Ollama model pull complete.")


# ---------------------------------------------------------------------------
# Step 1: genre + lyrics from the local LLM
# ---------------------------------------------------------------------------

LYRICS_SYSTEM = (
    "You are a songwriter. You write original songs only - never copy "
    "existing lyrics. Respond with ONLY a valid JSON object, no markdown, "
    "no commentary."
)

LYRICS_USER_TEMPLATE = """Write an original {genre} song in English.

Return ONLY this JSON object:
{{
  "title": "song title, 2-6 words",
  "style_prompt": "comma-separated music style tags for a music generator, e.g. 'upbeat country rock, acoustic guitar, driving drums, male vocals'",
  "lyrics": "full lyrics using structure tags like [verse], [chorus], [bridge] on their own lines, 16-28 lines total",
  "cover_art_prompt": "a vivid album-cover description in 1-2 sentences, no text or words in the image"
}}

Rules: original lyrics, no profanity, no artist names, no real people's names.
"""


def song_brief_from_llm(genre):
    """Ask Ollama for title/style/lyrics/cover prompt. Returns a dict."""
    payload = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "system": LYRICS_SYSTEM,
        "prompt": LYRICS_USER_TEMPLATE.format(genre=genre),
        "options": {"temperature": 0.9},
    }
    r = requests.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=600)
    r.raise_for_status()
    text = r.json().get("response", "").strip()
    # Strip accidental markdown fences.
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        brief = json.loads(text)
    except json.JSONDecodeError:
        # Fall back to extracting the first {...} block.
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            raise RuntimeError(f"LLM did not return JSON: {text[:200]}")
        brief = json.loads(m.group(0))
    for key in ("title", "style_prompt", "lyrics", "cover_art_prompt"):
        if key not in brief or not str(brief[key]).strip():
            raise RuntimeError(f"LLM response missing '{key}': {text[:200]}")
    return brief


def pick_genre(site_dir):
    """Random genre, avoiding yesterday's genre when possible."""
    yesterday_genre = None
    songs_dir = os.path.join(site_dir, "songs")
    if os.path.isdir(songs_dir):
        metas = sorted(f for f in os.listdir(songs_dir) if f.endswith(".json"))
        if metas:
            try:
                with open(os.path.join(songs_dir, metas[-1])) as fh:
                    yesterday_genre = json.load(fh).get("genre")
            except (OSError, json.JSONDecodeError):
                pass
    choices = [g for g in GENRES if g != yesterday_genre] or GENRES
    return random.choice(choices)


# ---------------------------------------------------------------------------
# Step 2: generate the song via the ACE-Step 1.5 REST API
# (docs: ACE-Step-1.5 repo, docs/en/API.md)
# ---------------------------------------------------------------------------

def release_task(style_prompt, lyrics):
    """POST /release_task -> task_id."""
    payload = {
        "prompt": style_prompt,
        "lyrics": lyrics,
        "audio_duration": SONG_DURATION,
        "audio_format": AUDIO_FORMAT,
        "vocal_language": VOCAL_LANGUAGE,
        "inference_steps": INFERENCE_STEPS,
        "thinking": THINKING,
        "use_cot_caption": USE_COT,
        "use_cot_language": USE_COT,
        "use_random_seed": True,
        "batch_size": 1,
        "task_type": "text2music",
    }
    r = requests.post(f"{ACESTEP_API_URL}/release_task", json=payload, timeout=60)
    r.raise_for_status()
    data = r.json().get("data", {})
    task_id = data.get("task_id")
    if not task_id:
        raise RuntimeError(f"/release_task returned no task_id: {r.text[:300]}")
    log(f"ACE-Step task submitted: {task_id}")
    return task_id


def wait_for_task(task_id):
    """Poll POST /query_result until the task succeeds or fails."""
    deadline = time.time() + TASK_TIMEOUT
    while time.time() < deadline:
        r = requests.post(f"{ACESTEP_API_URL}/query_result",
                          json={"task_id_list": [task_id]}, timeout=60)
        r.raise_for_status()
        items = r.json().get("data", [])
        if not items:
            time.sleep(10)
            continue
        status = items[0].get("status")
        if status == 1:  # succeeded
            # 'result' is a JSON-encoded string containing a list.
            raw = items[0].get("result", "[]")
            try:
                results = json.loads(raw) if isinstance(raw, str) else raw
            except json.JSONDecodeError:
                raise RuntimeError(f"Could not parse task result: {raw[:200]}")
            if not results:
                raise RuntimeError("Task succeeded but returned no files.")
            file_url = results[0].get("file")
            if not file_url:
                raise RuntimeError(f"Task result has no file URL: {raw[:200]}")
            return results[0]
        if status == 2:  # failed
            raise RuntimeError(f"ACE-Step task failed: {items[0].get('result', '')[:300]}")
        time.sleep(10)  # status 0 = queued/running
    raise RuntimeError(f"Timed out waiting for ACE-Step task {task_id}")


def download_song(file_url, dest_path):
    """GET /v1/audio?path=... -> save audio file."""
    url = file_url if file_url.startswith("http") else f"{ACESTEP_API_URL}{file_url}"
    log(f"Downloading song: {url}")
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(dest_path, "wb") as fh:
            for chunk in r.iter_content(chunk_size=65536):
                fh.write(chunk)
    size_mb = os.path.getsize(dest_path) / (1024 * 1024)
    log(f"Saved {dest_path} ({size_mb:.1f} MB)")


# ---------------------------------------------------------------------------
# Step 3: cover art (local, SD-Turbo via diffusers)
# ---------------------------------------------------------------------------

def generate_cover_art(prompt, dest_path):
    """Generate 512x512 cover art on the local GPU. No cloud involved."""
    import torch
    from diffusers import AutoPipelineForText2Image

    log(f"Generating cover art with {COVER_MODEL} ...")
    pipe = AutoPipelineForText2Image.from_pretrained(
        COVER_MODEL, torch_dtype=torch.float16, variant="fp16"
    ).to("cuda")
    image = pipe(
        prompt + ", album cover art, square format",
        num_inference_steps=COVER_STEPS,
        guidance_scale=0.0,
    ).images[0]
    image.save(dest_path)
    del pipe
    torch.cuda.empty_cache()
    log(f"Saved cover art: {dest_path}")


# ---------------------------------------------------------------------------
# Step 4: metadata + static archive page
# ---------------------------------------------------------------------------

def slugify(text):
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:60] or "untitled"


def load_all_songs(site_dir):
    songs_dir = os.path.join(site_dir, "songs")
    songs = []
    if os.path.isdir(songs_dir):
        for fname in sorted(os.listdir(songs_dir)):
            if fname.endswith(".json"):
                try:
                    with open(os.path.join(songs_dir, fname)) as fh:
                        songs.append(json.load(fh))
                except (OSError, json.JSONDecodeError):
                    continue
    songs.sort(key=lambda s: s.get("date", ""), reverse=True)
    return songs


def build_site(site_dir, songs):
    """Regenerate site/index.html: dark 'Daily Music' archive page."""
    cards = []
    for s in songs:
        title = html.escape(s.get("title", "Untitled"))
        genre = html.escape(s.get("genre", ""))
        date = html.escape(s.get("date", ""))
        lyrics = html.escape(s.get("lyrics", ""))
        audio = html.escape(s.get("audio_file", ""))
        cover = html.escape(s.get("cover_file", ""))
        cards.append(f"""
    <article class="card">
      <img class="cover" src="{cover}" alt="Cover art for {title}" loading="lazy">
      <div class="body">
        <h2>{title}</h2>
        <p class="meta">{genre} &middot; {date}</p>
        <audio controls preload="none" src="{audio}"></audio>
        <details><summary>Lyrics</summary><pre>{lyrics}</pre></details>
      </div>
    </article>""")

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(SITE_TITLE)}</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{ background:#0a0a0a; color:#e8e8e8; font-family:system-ui,sans-serif;
         margin:0; padding:2rem 1rem; }}
  header {{ text-align:center; margin-bottom:2.5rem; }}
  h1 {{ font-size:2.5rem; margin:0; }}
  .tagline {{ color:#999; margin-top:.5rem; }}
  .grid {{ display:grid; gap:1.5rem; max-width:900px; margin:0 auto; }}
  .card {{ display:flex; gap:1.25rem; background:#141414; border:1px solid #262626;
           border-radius:12px; padding:1.25rem; }}
  .cover {{ width:180px; height:180px; object-fit:cover; border-radius:8px; flex-shrink:0; }}
  .body {{ flex:1; min-width:0; }}
  .body h2 {{ margin:.1rem 0 .3rem; }}
  .meta {{ color:#999; margin:0 0 .8rem; }}
  audio {{ width:100%; margin-bottom:.6rem; }}
  details summary {{ cursor:pointer; color:#bbb; }}
  pre {{ white-space:pre-wrap; color:#ccc; font-size:.9rem; }}
  @media (max-width:640px) {{ .card {{ flex-direction:column; }} .cover {{ width:100%; height:auto; }} }}
</style>
</head>
<body>
<header>
  <h1>{html.escape(SITE_TITLE)}</h1>
  <p class="tagline">One AI-generated song every day. Composed locally, no cloud.</p>
</header>
<div class="grid">
{''.join(cards) if cards else '<p style="text-align:center;color:#777">No songs yet. The agent has not run.</p>'}
</div>
</body>
</html>"""
    with open(os.path.join(site_dir, "index.html"), "w", encoding="utf-8") as fh:
        fh.write(page)
    log(f"Rebuilt index.html with {len(songs)} song(s).")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    log("=== Daily Music Agent starting ===")
    os.makedirs(os.path.join(SITE_DIR, "songs"), exist_ok=True)
    os.makedirs(os.path.join(SITE_DIR, "covers"), exist_ok=True)

    # 0. Services up?
    wait_for(f"{ACESTEP_API_URL}/health", "ACE-Step API", WAIT_TIMEOUT)
    wait_for(f"{OLLAMA_URL}/api/tags", "Ollama", WAIT_TIMEOUT)
    ensure_ollama_model()

    # 1. Genre + lyrics from local LLM.
    genre = pick_genre(SITE_DIR)
    log(f"Today's genre: {genre}")
    brief = song_brief_from_llm(genre)
    title = brief["title"].strip()
    log(f"Title: {title}")

    date_str = datetime.date.today().isoformat()
    slug = slugify(title)
    base = f"{date_str}_{slug}"
    audio_ext = AUDIO_FORMAT if AUDIO_FORMAT != "wav32" else "wav"
    audio_rel = f"songs/{base}.{audio_ext}"
    cover_rel = f"covers/{base}.png"
    audio_path = os.path.join(SITE_DIR, audio_rel)
    cover_path = os.path.join(SITE_DIR, cover_rel)

    # 2. Generate the song with ACE-Step.
    task_id = release_task(brief["style_prompt"], brief["lyrics"])
    result = wait_for_task(task_id)
    download_song(result["file"], audio_path)

    # 3. Cover art, generated locally on the GPU.
    try:
        generate_cover_art(brief["cover_art_prompt"], cover_path)
    except Exception as e:  # cover art must never kill the song
        log(f"WARNING: cover art failed ({e}); continuing without it.")
        cover_rel = ""

    # 4. Metadata + archive page.
    meta = {
        "title": title,
        "genre": genre,
        "date": date_str,
        "style_prompt": brief["style_prompt"],
        "lyrics": brief["lyrics"],
        "audio_file": audio_rel,
        "cover_file": cover_rel,
        "task_id": task_id,
        "duration": SONG_DURATION,
    }
    meta_path = os.path.join(SITE_DIR, "songs", f"{base}.json")
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
    build_site(SITE_DIR, load_all_songs(SITE_DIR))

    log(f"=== Done: '{title}' ({genre}, {date_str}) ===")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"FATAL: {e}")
        sys.exit(1)
