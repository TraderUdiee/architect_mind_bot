import os
import re
import json
import base64
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import gdown
import requests
from telegram import Update
from telegram.ext import Application, MessageHandler, ContextTypes, filters

TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
OPENROUTER_API_KEY = os.environ["OPENROUTER_API_KEY"]
MODEL = "openai/whisper-large-v3-turbo"
CHUNK_SECONDS = 300
WORK_DIR = "/tmp/amwork"
STATE_FILE = os.path.join(WORK_DIR, "state.json")
os.makedirs(WORK_DIR, exist_ok=True)

DRIVE_RE = re.compile(r"https?://(?:drive|docs)\.google\.com/\S+")
TIME_RE = re.compile(r"(\d{1,2}(?::\d{2}){1,2})")


# ---------- tiny web server so the host sees an open port ----------
class Ping(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *args):
        pass


def run_server():
    port = int(os.environ.get("PORT", "10000"))
    HTTPServer(("0.0.0.0", port), Ping).serve_forever()


# ---------- small memory of which link belongs to which chat ----------
def load_state():
    try:
        with open(STATE_FILE) as f:
            return json.load(f)
    except Exception:
        return {}


def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f)


def audio_path(chat_id):
    return os.path.join(WORK_DIR, f"audio_{chat_id}.mp3")


def to_seconds(t):
    parts = [int(p) for p in t.split(":")]
    secs = 0
    for p in parts:
        secs = secs * 60 + p
    return secs


def fmt(secs):
    secs = int(secs)
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


# ---------- download ----------
def download_audio(link, chat_id):
    raw = os.path.join(WORK_DIR, f"raw_{chat_id}")
    for f in os.listdir(WORK_DIR):
        if f.startswith(f"raw_{chat_id}"):
            os.remove(os.path.join(WORK_DIR, f))
    id_match = re.search(r"/d/([\w-]+)|[?&]id=([\w-]+)", link)
    if not id_match:
        raise RuntimeError("That does not look like a Google Drive file link.")
    file_id = id_match.group(1) or id_match.group(2)
    out = gdown.download(id=file_id, output=raw, quiet=True)
    if not out or not os.path.exists(out):
        raise RuntimeError("Could not download the file. Check that the link is set to Anyone with the link.")
    final = audio_path(chat_id)
    subprocess.run(
        ["ffmpeg", "-y", "-i", out, "-vn", "-ac", "1", "-ar", "16000", "-b:a", "48k", final],
        check=True, capture_output=True,
    )
    os.remove(out)
    return final


# ---------- transcription ----------
def transcribe_chunk(path):
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    r = requests.post(
        "https://openrouter.ai/api/v1/audio/transcriptions",
        headers={"Authorization": f"Bearer {OPENROUTER_API_KEY}"},
        json={
            "model": MODEL,
            "input_audio": {"data": b64, "format": "mp3"},
            "response_format": "verbose_json",
            "language": "en",
        },
        timeout=300,
    )
    r.raise_for_status()
    return r.json()


def transcribe_full(audio, chat_id):
    chunk_dir = os.path.join(WORK_DIR, f"chunks_{chat_id}")
    shutil.rmtree(chunk_dir, ignore_errors=True)
    os.makedirs(chunk_dir)
    subprocess.run(
        ["ffmpeg", "-y", "-i", audio, "-f", "segment", "-segment_time", str(CHUNK_SECONDS),
         "-c", "copy", os.path.join(chunk_dir, "c_%03d.mp3")],
        check=True, capture_output=True,
    )
    lines = []
    total = 0.0
    files = sorted(os.listdir(chunk_dir))
    for i, name in enumerate(files):
        data = None
        for attempt in range(3):
            try:
                data = transcribe_chunk(os.path.join(chunk_dir, name))
                break
            except Exception:
                if attempt == 2:
                    raise
        offset = i * CHUNK_SECONDS
        segments = data.get("segments") or []
        if segments:
            for seg in segments:
                text = seg.get("text", "").strip()
                if text:
                    lines.append(f"[{fmt(offset + seg.get('start', 0))}] {text}")
        else:
            lines.append(f"[{fmt(offset)}] {data.get('text', '').strip()}")
        total += data.get("usage", {}).get("cost", 0) or 0
    shutil.rmtree(chunk_dir, ignore_errors=True)
    return "\n".join(lines), total


# ---------- Telegram handlers ----------
async def handle_link(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text or ""
    m = DRIVE_RE.search(text)
    if not m:
        return
    link = m.group(0)
    chat_id = str(update.effective_chat.id)
    await update.message.reply_text("Got it. Downloading and transcribing, this can take a few minutes.")
    try:
        audio = download_audio(link, chat_id)
        state = load_state()
        state[chat_id] = link
        save_state(state)
        transcript, cost = transcribe_full(audio, chat_id)
        out = os.path.join(WORK_DIR, f"transcript_{chat_id}.txt")
        with open(out, "w", encoding="utf-8") as f:
            f.write(transcript)
        with open(out, "rb") as f:
            await update.message.reply_document(
                f, filename="transcript.txt",
                caption=f"Done. Cost about ${cost:.4f}. Send clip commands like:\nclip 02:15 03:40 hook one",
            )
    except Exception as e:
        await update.message.reply_text(f"Something went wrong: {e}")


async def handle_clip(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text or ""
    chat_id = str(update.effective_chat.id)
    jobs = []
    for line in text.splitlines():
        line = line.strip()
        if line.lower().startswith("clip"):
            line = line[4:].strip()
        times = TIME_RE.findall(line)
        if len(times) >= 2:
            label = TIME_RE.sub("", line).replace("to", "").replace("-", "").strip()
            jobs.append((to_seconds(times[0]), to_seconds(times[1]), label))
    if not jobs:
        await update.message.reply_text("I could not read any ranges. Example:\nclip 02:15 03:40 hook one")
        return
    try:
        audio = audio_path(chat_id)
        if not os.path.exists(audio):
            state = load_state()
            link = state.get(chat_id)
            if not link:
                await update.message.reply_text("I have no audio saved. Send the Drive link again first.")
                return
            await update.message.reply_text("Re-fetching the audio first, one moment.")
            audio = download_audio(link, chat_id)
        for n, (start, end, label) in enumerate(jobs, 1):
            if end <= start:
                await update.message.reply_text(f"Range {n}: end must be after start.")
                continue
            name = re.sub(r"[^A-Za-z0-9_-]+", "_", label) if label else f"clip_{n}"
            out = os.path.join(WORK_DIR, f"{name}_{n}.mp3")
            subprocess.run(
                ["ffmpeg", "-y", "-ss", str(start), "-to", str(end), "-i", audio, "-c", "copy", out],
                check=True, capture_output=True,
            )
            with open(out, "rb") as f:
                await update.message.reply_audio(f, filename=os.path.basename(out),
                                                 caption=f"{fmt(start)} to {fmt(end)}")
            os.remove(out)
    except Exception as e:
        await update.message.reply_text(f"Something went wrong: {e}")


async def router(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = (update.message.text or "").strip()
    if DRIVE_RE.search(text):
        await handle_link(update, context)
    elif text.lower().startswith("clip") or TIME_RE.search(text):
        await handle_clip(update, context)
    else:
        await update.message.reply_text("Send a Google Drive link to transcribe, or a clip command like: clip 02:15 03:40")


def main():
    threading.Thread(target=run_server, daemon=True).start()
    app = Application.builder().token(TELEGRAM_TOKEN).build()
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, router))
    app.run_polling()


if __name__ == "__main__":
    main()
