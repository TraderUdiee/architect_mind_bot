import os
import re
import json
import base64
import shutil
import subprocess
import threading
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer

import gdown
import requests
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import Application, CallbackQueryHandler, MessageHandler, ContextTypes, filters

TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
OPENROUTER_API_KEY = os.environ["OPENROUTER_API_KEY"]
VERSION = "v5"  # shows in the bot's reply, so you know the new code is live
MODEL = "openai/whisper-large-v3-turbo"
CHUNK_SECONDS = 120
MAX_TELEGRAM_BYTES = 20 * 1024 * 1024  # Telegram bots cannot download bigger files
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

    def do_HEAD(self):  # some uptime monitors only send HEAD
        self.send_response(200)
        self.end_headers()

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


# ---------- helpers ----------
def run_ffmpeg(args):
    result = subprocess.run(["ffmpeg", "-y", *args], capture_output=True, text=True, errors="replace")
    if result.returncode != 0:
        raise RuntimeError("ffmpeg failed: " + result.stderr[-500:])


async def report_error(update, error):
    traceback.print_exc()  # full details go to the Render logs
    where = traceback.extract_tb(error.__traceback__)[-1]
    await update.message.reply_text(
        f"Something went wrong ({VERSION}): {type(error).__name__} in {where.name}, "
        f"line {where.lineno}: {str(error)[:1000]}"
    )


# ---------- download ----------
def clear_raw(chat_id):
    for f in os.listdir(WORK_DIR):
        if f.startswith(f"raw_{chat_id}"):
            os.remove(os.path.join(WORK_DIR, f))
    return os.path.join(WORK_DIR, f"raw_{chat_id}")


def convert_audio(downloaded, chat_id):
    final = audio_path(chat_id)
    run_ffmpeg(["-i", downloaded, "-vn", "-ac", "1", "-ar", "16000", "-b:a", "48k", final])
    os.remove(downloaded)
    return final


def download_audio(link, chat_id):
    raw = clear_raw(chat_id)
    id_match = re.search(r"/d/([\w-]+)|[?&]id=([\w-]+)", link)
    if not id_match:
        raise RuntimeError("That does not look like a Google Drive file link.")
    file_id = id_match.group(1) or id_match.group(2)
    downloaded = gdown.download(id=file_id, output=raw, quiet=True)
    if not downloaded or not os.path.exists(downloaded):
        raise RuntimeError("Could not download the file. Check that the link is set to Anyone with the link.")
    return convert_audio(downloaded, chat_id)


async def download_telegram(bot, file_id, chat_id):
    raw = clear_raw(chat_id)
    tg_file = await bot.get_file(file_id)
    await tg_file.download_to_drive(raw)
    return convert_audio(raw, chat_id)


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
    run_ffmpeg(["-i", audio, "-f", "segment", "-segment_time", str(CHUNK_SECONDS),
                "-c", "copy", os.path.join(chunk_dir, "c_%03d.mp3")])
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
async def transcribe_and_send(update, audio, chat_id, source):
    state = load_state()
    state[chat_id] = source  # a Drive link, or {"file_id": ...} for Telegram audio
    save_state(state)
    transcript, cost = transcribe_full(audio, chat_id)
    if not transcript.strip():
        await update.message.reply_text("I did not hear any words in that audio.")
        return
    # One file per request, so an older button still gives its own transcript
    job = str(update.message.message_id)
    with open(transcript_path(chat_id, job), "w", encoding="utf-8") as f:
        f.write(transcript)
    buttons = InlineKeyboardMarkup([[
        InlineKeyboardButton("Telegram message", callback_data=f"t:msg:{job}"),
        InlineKeyboardButton(".txt file", callback_data=f"t:txt:{job}"),
    ]])
    await update.message.reply_text(
        f"Done. Cost about ${cost:.4f}. How do you want the transcript?", reply_markup=buttons
    )


def transcript_path(chat_id, job):
    return os.path.join(WORK_DIR, f"transcript_{chat_id}_{job}.txt")


def split_text(text, limit=4000):
    """Telegram messages hold about 4,096 characters, so long transcripts are split."""
    parts, current = [], ""
    for line in text.splitlines():
        while len(line) > limit:
            if current:
                parts.append(current)
                current = ""
            parts.append(line[:limit])
            line = line[limit:]
        if current and len(current) + len(line) + 1 > limit:
            parts.append(current)
            current = ""
        current = f"{current}\n{line}" if current else line
    if current:
        parts.append(current)
    return parts


async def handle_choice(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    _, kind, job = query.data.split(":")
    path = transcript_path(str(query.message.chat.id), job)
    try:
        if not os.path.exists(path):
            await query.message.reply_text("That transcript is no longer saved. Send the audio again.")
            return
        if kind == "txt":
            with open(path, "rb") as f:
                await query.message.reply_document(
                    f, filename="transcript.txt",
                    caption="Send clip commands like:\nclip 02:15 03:40 hook one",
                )
        else:
            with open(path, encoding="utf-8") as f:
                for part in split_text(f.read()):
                    await query.message.reply_text(part)
    except Exception:
        traceback.print_exc()
        await query.message.reply_text("I could not send the transcript. Tap the button again.")


async def handle_link(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text or ""
    m = DRIVE_RE.search(text)
    if not m:
        return
    link = m.group(0)
    chat_id = str(update.effective_chat.id)
    await update.message.reply_text(f"Got it ({VERSION}). Downloading and transcribing, this can take a few minutes.")
    try:
        audio = download_audio(link, chat_id)
        await transcribe_and_send(update, audio, chat_id, link)
    except Exception as e:
        await report_error(update, e)


async def handle_media(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Voice notes, audio files, videos and audio/video sent as documents."""
    msg = update.message
    media = msg.voice or msg.audio or msg.video or msg.video_note or msg.document
    if not media:
        return
    if (media.file_size or 0) > MAX_TELEGRAM_BYTES:
        await msg.reply_text(
            "That file is over 20 MB, the most a Telegram bot can download. "
            "Put it on Google Drive and send me the link."
        )
        return
    chat_id = str(update.effective_chat.id)
    await msg.reply_text(f"Got it ({VERSION}). Transcribing now.")
    try:
        audio = await download_telegram(context.bot, media.file_id, chat_id)
        await transcribe_and_send(update, audio, chat_id, {"file_id": media.file_id})
    except Exception as e:
        await report_error(update, e)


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
            label = re.sub(r"\bto\b|-", "", TIME_RE.sub("", line)).strip()
            jobs.append((to_seconds(times[0]), to_seconds(times[1]), label))
    if not jobs:
        await update.message.reply_text("I could not read any ranges. Example:\nclip 02:15 03:40 hook one")
        return
    try:
        audio = audio_path(chat_id)
        if not os.path.exists(audio):
            state = load_state()
            source = state.get(chat_id)
            if not source:
                await update.message.reply_text("I have no audio saved. Send the audio or Drive link again first.")
                return
            await update.message.reply_text("Re-fetching the audio first, one moment.")
            if isinstance(source, dict):
                audio = await download_telegram(context.bot, source["file_id"], chat_id)
            else:
                audio = download_audio(source, chat_id)
        for n, (start, end, label) in enumerate(jobs, 1):
            if end <= start:
                await update.message.reply_text(f"Range {n}: end must be after start.")
                continue
            name = re.sub(r"[^A-Za-z0-9_-]+", "_", label) if label else f"clip_{n}"
            clip_file = os.path.join(WORK_DIR, f"{name}_{n}.mp3")
            run_ffmpeg(["-ss", str(start), "-to", str(end), "-i", audio, "-c", "copy", clip_file])
            with open(clip_file, "rb") as f:
                await update.message.reply_audio(f, filename=os.path.basename(clip_file),
                                                 caption=f"{fmt(start)} to {fmt(end)}")
            os.remove(clip_file)
    except Exception as e:
        await report_error(update, e)


async def router(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = (update.message.text or "").strip()
    if DRIVE_RE.search(text):
        await handle_link(update, context)
    elif text.lower().startswith("clip") or TIME_RE.search(text):
        await handle_clip(update, context)
    else:
        await update.message.reply_text("Send a voice note, an audio or video file, or a Google Drive link to transcribe. "
            "For a clip, send: clip 02:15 03:40")


def main():
    threading.Thread(target=run_server, daemon=True).start()
    app = Application.builder().token(TELEGRAM_TOKEN).build()
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, router))
    app.add_handler(CallbackQueryHandler(handle_choice, pattern=r"^t:"))
    app.add_handler(MessageHandler(
        filters.VOICE | filters.AUDIO | filters.VIDEO | filters.VIDEO_NOTE
        | filters.Document.AUDIO | filters.Document.VIDEO,
        handle_media,
    ))
    app.run_polling()


if __name__ == "__main__":
    main()
