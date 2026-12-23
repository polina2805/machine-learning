import base64
import datetime
import hashlib
import io
import json
import os
import random
import re
import subprocess
import tempfile
import traceback
import uuid
import wave

import cv2
import numpy as np
import psycopg2
import requests
import streamlit as st
import whisper
from PIL import Image, ImageOps
from audio_recorder_streamlit import audio_recorder
from ultralytics import YOLO

from crypto_analysis import render_crypto

# ============================================================
# CONFIGURATION
# ============================================================
st.set_page_config(page_title="RAG - лаборатория", page_icon="🤖", layout="wide", initial_sidebar_state="expanded")

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2:3b"

DB_CONFIG = dict(host="127.0.0.1", port=5433, dbname="ragdb", user="postgres", password=os.getenv("PGPASSWORD"))

TOP_K_DEFAULT = 3
WHISPER_MODEL_NAME = "base"
MAC_VOICE = "Milena"

# --- Ответы на любые вопросы ---
DEFAULT_CITY = "Amsterdam"  # город для погоды, если в вопросе его нет (можно поменять в боковой панели)
LECTURE_TOPICS = "машинное обучение, переобучение, обобщение, обучающая и тестовая выборки, нейронные сети, модели ИИ"
MODES = ["Авто", "Только лекции", "Без лекций"]

# Слова, по которым вопрос сразу уходит в нужный инструмент (до того, как подключится модель-маршрутизатор)
STRONG_LECTURE_KEYWORDS = ("лекци", "переобуч", "обобщ", "обучающ", "тестов", "нейронн", "машинн", "градиент")
TIME_KEYWORDS = (
    "который час", "сколько времени", "сколько сейчас времени", "какое сегодня число", "какое число",
    "какой сегодня день", "какая сегодня дата", "какой день недели", "сегодняшняя дата",
)
WEATHER_KEYWORDS = (
    "погод", "прогноз", "температур", "градус", "дожд", "снег", "зонт", "ветер", "холодно", "жарко",
)
WEB_KEYWORDS = ("в интернете", "загугли", "новости", "курс доллара", "курс евро", "курс валют")

# --- Wav2Lip: лежит в отдельной папке и запускается отдельным Python ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
W2L_DIR = os.path.join(BASE_DIR, "Wav2Lip")
W2L_PYTHON = os.path.join(BASE_DIR, "wav2lip-venv", "bin", "python")
W2L_CHECKPOINT = os.path.join(W2L_DIR, "checkpoints", "wav2lip_gan.pth")
W2L_S3FD = os.path.join(W2L_DIR, "face_detection", "detection", "sfd", "s3fd.pth")
W2L_FPS = 25
W2L_MAX_SIDE = 720  # фото уменьшается до такого размера: быстрее считается
W2L_TIMEOUT = 30 * 60  # максимум 30 минут на один ответ
DEFAULT_AVATAR_PATH = os.path.join(BASE_DIR, "avatar.jpg")  # можно положить своё фото сюда


# ============================================================
# MODELS
# ============================================================
@st.cache_resource
def load_whisper():
    return whisper.load_model(WHISPER_MODEL_NAME)


@st.cache_resource
def load_yolo():
    return YOLO("yolov8n.pt")


# ============================================================
# LLM / RAG FUNCTIONS
# ============================================================
def llm_chat(messages, num_predict=150, temperature=0.1) -> str:
    """Один запрос к локальной модели в Ollama."""
    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": CHAT_MODEL,
            "messages": messages,
            "stream": False,
            "options": {"num_predict": num_predict, "temperature": temperature},
        },
        timeout=600,
    )
    response.raise_for_status()
    return response.json().get("message", {}).get("content", "").strip()


def get_embedding(text: str) -> list:
    response = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["embedding"]


def retrieve_context(question: str, k: int = TOP_K_DEFAULT):
    embedding = get_embedding(question)
    embedding_str = "[" + ",".join(map(str, embedding)) + "]"

    with psycopg2.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT title, chunk_number, content, embedding <=> %s::vector AS distance "
                "FROM documents ORDER BY embedding <=> %s::vector LIMIT %s",
                (embedding_str, embedding_str, k),
            )
            results = cur.fetchall()

            # Если в топе нет слова "переобучение", принудительно добавим нужный чанк
            if "переобуч" in question.lower():
                if not any("переобуч" in row[2].lower() for row in results):
                    cur.execute(
                        "SELECT title, chunk_number, content, 0.0 AS distance "
                        "FROM documents WHERE content ILIKE '%%переобуч%%' LIMIT 1"
                    )
                    extra = cur.fetchone()
                    if extra:
                        results.append(extra)
            return results


def ask_ollama(question: str, context_rows) -> str:
    """Ответ по лекциям (RAG)."""
    if not context_rows:
        return "В предоставленных лекциях ответа нет."

    context = "\n\n---\n\n".join(
        [f"Источник: {t}, фрагмент: {n}\n{c}" for t, n, c, d in context_rows]
    )

    system_prompt = (
        "Ты — RAG-ассистент. Отвечай на русском языке. "
        "Используй информацию из контекста. "
        "Если в одном из фрагментов есть определение нужного понятия, дай его своими словами. "
        "Не пиши, что ответа нет, если в тексте есть описание."
    )

    user_prompt = f"Вопрос: {question}\n\nКонтекст:\n{context}"
    answer = llm_chat(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        num_predict=150,
    )

    replacements = {
        "generalization": "обобщение",
        "generalize": "обобщать",
        "overfitting": "переобучение",
        "training": "обучение",
        "learning": "обучение",
    }
    for eng, rus in replacements.items():
        answer = answer.replace(eng, rus).replace(eng.capitalize(), rus.capitalize())

    return answer


# ============================================================
# ЛЮБЫЕ ВОПРОСЫ: время, погода, интернет, обычный разговор
# ============================================================
WEEKDAYS = ["понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье"]
MONTHS = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября",
          "ноября", "декабря"]

WEATHER_CODES = {
    0: "ясно", 1: "преимущественно ясно", 2: "переменная облачность", 3: "пасмурно",
    45: "туман", 48: "изморозь и туман",
    51: "слабая морось", 53: "морось", 55: "сильная морось", 56: "ледяная морось", 57: "сильная ледяная морось",
    61: "небольшой дождь", 63: "дождь", 65: "сильный дождь", 66: "ледяной дождь", 67: "сильный ледяной дождь",
    71: "небольшой снег", 73: "снег", 75: "сильный снег", 77: "снежная крупа",
    80: "небольшой ливень", 81: "ливень", 82: "сильный ливень", 85: "снегопад", 86: "сильный снегопад",
    95: "гроза", 96: "гроза с градом", 99: "сильная гроза с градом",
}


def now_text() -> str:
    now = datetime.datetime.now()
    return f"{WEEKDAYS[now.weekday()]}, {now.day} {MONTHS[now.month - 1]} {now.year} года, {now:%H:%M}"


def choose_route(question: str, mode: str, use_web: bool) -> str:
    """Выбирает, чем отвечать: lectures / time / weather / web / chat."""
    q = question.lower()

    if mode == "Только лекции":
        return "lectures"
    if mode != "Без лекций" and any(k in q for k in STRONG_LECTURE_KEYWORDS):
        return "lectures"
    if any(k in q for k in TIME_KEYWORDS):
        return "time"
    if any(k in q for k in WEATHER_KEYWORDS):
        return "weather"
    if use_web and any(k in q for k in WEB_KEYWORDS):
        return "web"

    # Остальное решает сама модель
    route = "chat"
    try:
        prompt = (
            "Ты — маршрутизатор вопросов. Выбери ровно одну категорию и ответь ОДНИМ словом.\n"
            f"lectures — вопрос про учебный курс ({LECTURE_TOPICS}).\n"
            "web — нужны свежие факты из интернета: новости, курсы валют, цены, спорт, "
            "кто сейчас занимает должность, что случилось недавно.\n"
            "chat — всё остальное: повседневные вопросы, советы, рецепты, объяснения, перевод, разговор.\n\n"
            f"Вопрос: {question}\nОтвет:"
        )
        answer = llm_chat([{"role": "user", "content": prompt}], num_predict=6, temperature=0).lower()
        for name in ("lectures", "web", "chat"):
            if name in answer:
                route = name
                break
    except Exception as e:
        print(f"Маршрутизатор не сработал: {e}")

    if route == "lectures" and mode == "Без лекций":
        route = "chat"
    if route == "web" and not use_web:
        route = "chat"
    return route


def extract_city(question: str, default_city: str) -> str:
    """Достаёт город из вопроса (в именительном падеже). Если города нет, берёт город по умолчанию."""
    try:
        prompt = (
            "Из вопроса достань название города, о погоде в котором спрашивают, в именительном падеже. "
            "Ответь только названием города. Если города в вопросе нет, ответь NONE.\n\n"
            f"Вопрос: {question}\nГород:"
        )
        city = llm_chat([{"role": "user", "content": prompt}], num_predict=12, temperature=0)
        city = city.splitlines()[0].strip(" .\"'«»") if city else ""
        if city and city.upper() != "NONE" and len(city) <= 40:
            return city
    except Exception as e:
        print(f"Не удалось определить город: {e}")
    return default_city


def get_weather(city: str):
    """Погода через Open-Meteo (бесплатно, без ключа). Возвращает (название места, текст с данными)."""
    geo = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1, "language": "ru", "format": "json"},
        timeout=15,
    )
    geo.raise_for_status()
    found = (geo.json().get("results") or [])
    if not found:
        raise LookupError(f"Не нашёл город «{city}»")
    place = found[0]
    label = place.get("name", city)

    resp = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "current": "temperature_2m,apparent_temperature,relative_humidity_2m,precipitation,weather_code,wind_speed_10m",
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
            "wind_speed_unit": "ms",
            "timezone": "auto",
            "forecast_days": 3,
        },
        timeout=15,
    )
    resp.raise_for_status()
    data = resp.json()
    cur = data["current"]
    daily = data["daily"]

    lines = [
        f"Место: {label}",
        f"Сейчас: {cur['temperature_2m']:.0f}°C, ощущается как {cur['apparent_temperature']:.0f}°C, "
        f"{WEATHER_CODES.get(cur['weather_code'], 'без описания')}, ветер {cur['wind_speed_10m']:.0f} м/с, "
        f"влажность {cur['relative_humidity_2m']}%, осадки сейчас {cur['precipitation']} мм",
    ]
    names = ["Сегодня", "Завтра", "Послезавтра"]
    for i, day in enumerate(daily["time"]):
        prob = daily["precipitation_probability_max"][i]
        lines.append(
            f"{names[i]} ({day}): от {daily['temperature_2m_min'][i]:.0f}°C до {daily['temperature_2m_max'][i]:.0f}°C, "
            f"{WEATHER_CODES.get(daily['weather_code'][i], 'без описания')}, "
            f"вероятность осадков {prob if prob is not None else 'неизвестна'}%"
        )
    return label, "\n".join(lines)


def web_search(query: str, max_results: int = 5):
    """Поиск в интернете через DuckDuckGo (нужен пакет ddgs)."""
    try:
        from ddgs import DDGS
    except ImportError:
        try:
            from duckduckgo_search import DDGS
        except ImportError:
            raise RuntimeError("для поиска в интернете нужно установить пакет: pip install ddgs")
    results = DDGS().text(query, region="ru-ru", max_results=max_results)
    return [r for r in results if r.get("body")]


def ask_general(question: str, history, extra_system: str = "") -> str:
    """Обычный разговор: повседневные вопросы без лекций."""
    system_prompt = (
        "Ты дружелюбный голосовой ассистент. Отвечай на русском языке коротко: 2–4 предложения, "
        "без списков и markdown, потому что ответ будет озвучен. "
        "Если вопрос требует актуальных данных, которых у тебя нет (новости, курсы, результаты матчей), "
        "честно скажи об этом и не выдумывай факты. "
        f"Сегодня {now_text()}. " + extra_system
    )
    messages = [{"role": "system", "content": system_prompt}]
    for m in history[-6:]:
        messages.append({"role": m["role"], "content": m["content"].replace("🎤 ", "")})
    messages.append({"role": "user", "content": question})
    return llm_chat(messages, num_predict=220, temperature=0.3)


def answer_question(question, mode, top_k, default_city, use_web, history) -> dict:
    """Главная функция: выбирает источник и возвращает {"text", "source", "links"}."""
    route = choose_route(question, mode, use_web)

    if route == "lectures":
        ctx = retrieve_context(question, k=top_k)
        text = ask_ollama(question, ctx)
        titles = sorted({str(row[0]) for row in ctx})
        source = "📚 Ответ по лекциям" + (": " + ", ".join(titles) if titles else "")
        return {"text": text, "source": source, "links": []}

    if route == "time":
        return {"text": f"Сегодня {now_text()}.", "source": "🕒 Время компьютера", "links": []}

    if route == "weather":
        city = extract_city(question, default_city)
        try:
            label, facts = get_weather(city)
        except LookupError as e:
            return {"text": f"{e}. Назови город точнее.", "source": "⚠️ Погода", "links": []}
        except Exception as e:
            print(f"Ошибка погоды: {e}")
            return {"text": "Не получилось узнать погоду: нет связи с сервисом погоды. Проверь интернет.",
                    "source": "⚠️ Погода", "links": []}
        try:
            text = llm_chat(
                [
                    {"role": "system", "content": (
                        "Ты помощник по погоде. Ответь на русском языке на вопрос пользователя в 2–3 предложениях, "
                        "используя ТОЛЬКО данные ниже. Числа не меняй и не придумывай. Без списков и markdown.")},
                    {"role": "user", "content": f"Вопрос: {question}\n\nДанные о погоде:\n{facts}"},
                ],
                num_predict=200,
            )
        except Exception:
            text = facts
        return {"text": text, "source": f"🌦 Данные о погоде: Open-Meteo, {label}", "links": []}

    if route == "web":
        try:
            results = web_search(question)
            if not results:
                raise RuntimeError("поиск ничего не нашёл")
            context = "\n".join(
                f"[{i}] {r.get('title', '')}: {r.get('body', '')}" for i, r in enumerate(results, 1)
            )
            text = llm_chat(
                [
                    {"role": "system", "content": (
                        f"Сегодня {now_text()}. Ответь на русском языке на вопрос пользователя в 2–4 предложениях, "
                        "используя результаты поиска ниже. Если в них нет ответа, так и скажи. "
                        "Без списков и markdown.")},
                    {"role": "user", "content": f"Вопрос: {question}\n\nРезультаты поиска:\n{context}"},
                ],
                num_predict=220,
            )
            links = [{"title": r.get("title", r.get("href", "")), "url": r.get("href", "")} for r in results[:3]]
            return {"text": text, "source": "🌐 Ответ по результатам поиска в интернете", "links": links}
        except Exception as e:
            print(f"Поиск в интернете не сработал: {e}")
            text = ask_general(question, history, "Доступа к интернету сейчас нет, скажи об этом, если нужны свежие данные.")
            return {"text": text, "source": f"⚠️ Поиск в интернете не сработал ({e}). Ответ модели без поиска.", "links": []}

    text = ask_general(question, history)
    return {"text": text, "source": "💭 Ответ модели без поиска, возможны неточности", "links": []}


# ============================================================
# AUDIO FUNCTIONS
# ============================================================
def transcribe_audio(audio_bytes: bytes) -> str:
    if not audio_bytes:
        return ""
    whisper_model = load_whisper()
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_audio:
            temp_audio.write(audio_bytes)
            temp_path = temp_audio.name
        result = whisper_model.transcribe(temp_path, language="ru", fp16=False)
        return result.get("text", "").strip()
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def speech_text(text: str) -> str:
    """Готовит текст для озвучки: убирает разметку и раскрывает знаки, которые голос читает плохо."""
    t = text.replace("🎤", "").replace("*", "").replace("#", "")
    t = t.replace("°C", " градусов").replace("°", " градусов").replace("%", " процентов")
    t = t.replace("м/с", " метров в секунду")
    t = re.sub(r"(?<=\d)\s*мм\b", " миллиметров", t)  # только после числа, чтобы не трогать слова вроде «программа»
    t = re.sub(r"(?<![\w])-(\d)", r"минус \1", t)
    return t.strip()


def generate_audio(text: str):
    """Озвучивает текст через macOS `say`, конвертирует в mp3 и возвращает байты."""
    clean_text = speech_text(text)
    if not clean_text:
        return None

    with tempfile.TemporaryDirectory() as tmp:
        aiff_path = os.path.join(tmp, "answer.aiff")
        mp3_path = os.path.join(tmp, "answer.mp3")
        try:
            subprocess.run(
                ["say", "-v", MAC_VOICE, "-o", aiff_path, clean_text],
                check=True,
                capture_output=True,
            )
            subprocess.run(
                ["ffmpeg", "-y", "-i", aiff_path, "-codec:a", "libmp3lame", "-qscale:a", "2", mp3_path],
                check=True,
                capture_output=True,
            )
            with open(mp3_path, "rb") as f:
                return f.read()
        except Exception as e:
            print(f"Ошибка генерации звука: {e}")
            return None


def audio_envelope(wav_path: str, fps: int) -> np.ndarray:
    """Громкость звука на каждый кадр видео, значения 0..1 (нужна для кивков головой на речи)."""
    with wave.open(wav_path) as wf:
        sr = wf.getframerate()
        data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0

    spf = max(1, sr // fps)
    n_frames = max(1, len(data) // spf + 1)
    env = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        chunk = data[i * spf:(i + 1) * spf]
        if len(chunk):
            env[i] = np.sqrt(np.mean(chunk ** 2))

    ref = np.percentile(env, 95) + 1e-6
    env = np.clip(env / ref, 0, 1) ** 0.8
    env = np.convolve(env, [0.2, 0.6, 0.2], mode="same")
    return np.clip(env, 0, 1)


# ============================================================
# MEDIA: плееры и картинки через base64 (st.audio / st.image / st.video
# у тебя не работают, потому что ломается раздача файлов сервером Streamlit)
# ============================================================
def render_audio(audio_bytes):
    if not audio_bytes:
        return
    b64 = base64.b64encode(audio_bytes).decode()
    st.markdown(
        f'<audio controls style="width:100%" src="data:audio/mpeg;base64,{b64}"></audio>',
        unsafe_allow_html=True,
    )


def render_video(video_bytes):
    if not video_bytes:
        return
    b64 = base64.b64encode(video_bytes).decode()
    st.markdown(
        f'<video controls playsinline style="width:100%;max-width:420px;border-radius:12px" '
        f'src="data:video/mp4;base64,{b64}"></video>',
        unsafe_allow_html=True,
    )


def show_image(img, width=None):
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode()
    size = f"width:{width}px;" if width else "width:100%;"
    st.markdown(
        f'<img src="data:image/jpeg;base64,{b64}" style="{size}border-radius:8px">',
        unsafe_allow_html=True,
    )


# ============================================================
# WAV2LIP
# ============================================================
def wav2lip_missing():
    """Список того, чего не хватает для запуска Wav2Lip (пустой список = всё готово)."""
    missing = []
    if not os.path.exists(W2L_PYTHON):
        missing.append("wav2lip-venv (отдельный Python для Wav2Lip)")
    if not os.path.exists(os.path.join(W2L_DIR, "inference.py")):
        missing.append("папка Wav2Lip")
    if not os.path.exists(W2L_CHECKPOINT):
        missing.append("Wav2Lip/checkpoints/wav2lip_gan.pth")
    if not os.path.exists(W2L_S3FD):
        missing.append("Wav2Lip/face_detection/detection/sfd/s3fd.pth")
    return missing


def prepare_photo_jpeg(photo_bytes: bytes) -> bytes:
    """Фото -> JPEG нужного размера (с учётом поворота с телефона), размеры чётные для h264."""
    pil = ImageOps.exif_transpose(Image.open(io.BytesIO(photo_bytes))).convert("RGB")
    pil.thumbnail((W2L_MAX_SIDE, W2L_MAX_SIDE))
    w, h = pil.size
    pil = pil.crop((0, 0, w - w % 2, h - h % 2))
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def ensure_wav2lip_patches():
    """Старый код Wav2Lip вызывает librosa.filters.mel с позиционными аргументами,
    а в новой librosa так нельзя. Правим audio.py один раз (повторно ничего не меняется)."""
    path = os.path.join(W2L_DIR, "audio.py")
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    old = "librosa.filters.mel(hp.sample_rate, hp.n_fft,"
    new = "librosa.filters.mel(sr=hp.sample_rate, n_fft=hp.n_fft,"
    if old in src:
        with open(path, "w", encoding="utf-8") as f:
            f.write(src.replace(old, new))


# Маленький скрипт, который запускается в окружении Wav2Lip и ищет лицо (тем же детектором, что и сам Wav2Lip)
FACE_PROBE_SCRIPT = '''import sys, json
import cv2
import numpy as np
import face_detection

img = cv2.imread(sys.argv[1])
detector = face_detection.FaceAlignment(face_detection.LandmarksType._2D, flip_input=False, device="cpu")
res = detector.get_detections_for_batch(np.array([img]))
box = None if res[0] is None else [int(v) for v in res[0]]
print("BOX:" + json.dumps(box))
'''


def detect_face_box(prepared_jpeg: bytes):
    """Рамка лица (x1, y1, x2, y2) на уменьшенном фото или None, если лицо не найдено."""
    if wav2lip_missing():
        return None
    os.makedirs(os.path.join(W2L_DIR, "temp"), exist_ok=True)
    with open(os.path.join(W2L_DIR, "_face_box.py"), "w", encoding="utf-8") as f:
        f.write(FACE_PROBE_SCRIPT)

    rel = f"temp/probe_{uuid.uuid4().hex[:8]}.jpg"
    path = os.path.join(W2L_DIR, rel)
    try:
        with open(path, "wb") as f:
            f.write(prepared_jpeg)
        proc = subprocess.run(
            [W2L_PYTHON, "_face_box.py", rel], cwd=W2L_DIR, capture_output=True, text=True, timeout=180
        )
        for line in proc.stdout.splitlines():
            if line.startswith("BOX:"):
                box = json.loads(line[4:])
                return tuple(box) if box else None
        print("Поиск лица не удался:", (proc.stderr or "")[-500:])
        return None
    except Exception as e:
        print(f"Поиск лица не удался: {e}")
        return None
    finally:
        if os.path.exists(path):
            os.remove(path)


def get_face_box(photo_bytes: bytes):
    """Рамка лица с кэшем: одно и то же фото ищем один раз."""
    cache = st.session_state.setdefault("face_boxes", {})
    key = hashlib.md5(photo_bytes).hexdigest()
    if key not in cache:
        cache[key] = detect_face_box(prepare_photo_jpeg(photo_bytes))
    return cache[key]


class LiveFace:
    """Оживляет готовые кадры: покачивания головы, кивки на речи и моргание."""

    def __init__(self, w, h, box, motion=0.6, blink=True, eye_dx=0.0, eye_dy=0.0):
        if box is None:  # лицо не нашли: берём примерное положение портрета
            fw = 0.5 * w
            fh = min(0.6 * h, fw * 1.25)
            box = (int((w - fw) / 2), int(0.12 * h), int((w + fw) / 2), int(0.12 * h + fh))
        self.box = tuple(int(v) for v in box)
        x1, y1, x2, y2 = self.box
        fw, fh = x2 - x1, y2 - y1

        self.w, self.h = w, h
        self.motion = motion
        self.blink = blink
        self.cx, self.cy = (x1 + x2) / 2, (y1 + y2) / 2

        eye_y = y1 + (0.38 + eye_dy) * fh
        sep = (0.22 + eye_dx) * fw
        self.eyes = [(self.cx - sep, eye_y), (self.cx + sep, eye_y)]
        self.ew = 0.115 * fw   # полуширина глаза
        self.eh = 0.05 * fw    # полувысота глаза
        self.k = w / 512.0     # масштаб движений под размер кадра
        self.skin = None

        rng = random.Random(7)
        self.blinks = []
        t = 1.0
        while t < 180:
            self.blinks.append(t)
            if rng.random() < 0.2:  # иногда моргаем два раза подряд
                self.blinks.append(t + 0.45)
            t += rng.uniform(2.5, 5.0)

    def blink_amount(self, t):
        """0 = глаза открыты, 1 = закрыты."""
        for b in self.blinks:
            d = t - b
            if 0 <= d < 0.30:
                if d < 0.08:
                    return d / 0.08
                if d < 0.14:
                    return 1.0
                return 1.0 - (d - 0.14) / 0.16
        return 0.0

    def _sample_skin(self, img):
        h, w = img.shape[:2]
        self.skin = []
        for ex, ey in self.eyes:
            x0, x1 = int(max(0, ex - self.ew * 0.6)), int(min(w, ex + self.ew * 0.6))
            y0, y1 = int(max(0, ey + self.eh * 1.6)), int(min(h, ey + self.eh * 2.8))
            patch = img[y0:y1, x0:x1]
            if patch.size == 0:
                color = np.array([150, 170, 210], dtype=np.float32)
            else:
                color = np.median(patch.reshape(-1, 3), axis=0).astype(np.float32)
            self.skin.append(color)

    def _draw_blink(self, img, amt):
        h, w = img.shape[:2]
        mask = np.zeros((h, w), dtype=np.float32)
        layer = np.zeros((h, w, 3), dtype=np.float32)
        lash = np.zeros((h, w), dtype=np.float32)

        for (ex, ey), color in zip(self.eyes, self.skin):
            cy = ey - self.eh + self.eh * amt  # веко опускается сверху вниз
            axes = (int(self.ew), max(1, int(self.eh * amt)))
            c = (int(ex), int(cy))
            cv2.ellipse(mask, c, axes, 0, 0, 360, 1.0, -1)
            cv2.ellipse(layer, c, axes, 0, 0, 360, tuple(float(v) for v in color), -1)
            if amt > 0.5:  # тёмная линия ресниц по нижнему краю века
                cv2.ellipse(lash, c, axes, 0, 15, 165, 1.0, max(1, int(self.eh * 0.18)))

        mask = cv2.GaussianBlur(mask, (0, 0), 1.6)
        layer = cv2.GaussianBlur(layer, (0, 0), 1.6)  # цвет уже умножен на маску, так края не темнеют
        out = img.astype(np.float32) * (1 - mask[..., None]) + layer

        if amt > 0.5:
            lash = cv2.GaussianBlur(lash, (0, 0), 0.8)[..., None]
            dark = np.mean(self.skin, axis=0) * 0.4
            out = out * (1 - lash) + dark * lash
        return np.clip(out, 0, 255).astype(np.uint8)

    def _move(self, img, t, a):
        m, k = self.motion, self.k
        two_pi = 2 * np.pi
        angle = m * (1.0 * np.sin(two_pi * 0.27 * t) + 0.5 * np.sin(two_pi * 0.71 * t + 1.0))
        dx = m * k * (3.0 * np.sin(two_pi * 0.19 * t) + 1.2 * np.sin(two_pi * 0.53 * t + 2.0))
        dy = m * k * (2.0 * np.sin(two_pi * 0.33 * t) + 3.0 * a)  # на громкой речи голова чуть кивает
        scale = 1.045 + m * 0.006 * np.sin(two_pi * 0.4 * t)       # лёгкий зум, чтобы не было видно краёв
        M = cv2.getRotationMatrix2D((self.cx, self.cy), float(angle), float(scale))
        M[0, 2] += dx
        M[1, 2] += dy
        return cv2.warpAffine(img, M, (self.w, self.h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def frame(self, img, t, a=0.0):
        if self.blink:
            if self.skin is None:
                self._sample_skin(img)
            amt = self.blink_amount(t)
            if amt > 0.02:
                img = self._draw_blink(img, amt)
        if self.motion > 0:
            img = self._move(img, t, a)
        return img


def make_eye_preview(photo_bytes: bytes, box, eye_dx, eye_dy):
    """Фото с рамкой лица (зелёная) и овалами глаз (красные) для настройки."""
    prepared = prepare_photo_jpeg(photo_bytes)
    img = cv2.imdecode(np.frombuffer(prepared, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    live = LiveFace(w, h, box, 0, False, eye_dx, eye_dy)
    x1, y1, x2, y2 = live.box
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), 2)
    for ex, ey in live.eyes:
        cv2.ellipse(img, (int(ex), int(ey)), (int(live.ew), int(live.eh)), 0, 0, 360, (0, 0, 255), 2)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def animate_video(raw_path, wav_path, audio_path, out_path, face_box, motion, blink, eye_dx, eye_dy):
    """Берёт видео от Wav2Lip, добавляет моргание и движения головы, склеивает со звуком в h264/aac."""
    cap = cv2.VideoCapture(raw_path)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Не удалось прочитать видео от Wav2Lip")

    h, w = frame.shape[:2]
    w2, h2 = w - w % 2, h - h % 2
    live = LiveFace(w, h, face_box, motion, blink, eye_dx, eye_dy)
    env = audio_envelope(wav_path, W2L_FPS)

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w2}x{h2}", "-r", str(W2L_FPS), "-i", "-",
        "-i", audio_path,
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest", "-movflags", "+faststart",
        out_path,
    ]
    log_path = out_path + ".log"
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=log)
        try:
            i = 0
            while ok:
                a = float(env[min(i, len(env) - 1)])
                out = live.frame(frame, i / W2L_FPS, a)[:h2, :w2]
                proc.stdin.write(np.ascontiguousarray(out).tobytes())
                ok, frame = cap.read()
                i += 1
            proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        proc.wait()
    cap.release()

    if proc.returncode != 0 or not os.path.exists(out_path):
        with open(log_path) as f:
            raise RuntimeError(f"ffmpeg: {f.read()[-400:]}")


def make_wav2lip_video(photo_bytes, mp3_bytes, face_box=None, motion=0.6, blink=True, eye_dx=0.0, eye_dy=0.0) -> bytes:
    """Фото + голосовой ответ -> mp4, где человек на фото говорит этот текст (Wav2Lip),
    плюс моргание и лёгкие движения головы."""
    missing = wav2lip_missing()
    if missing:
        raise RuntimeError("Wav2Lip не настроен, не хватает: " + ", ".join(missing))

    ensure_wav2lip_patches()
    os.makedirs(os.path.join(W2L_DIR, "temp"), exist_ok=True)

    # Wav2Lip определяет тип файла по split('.')[1], поэтому даём короткие относительные пути без лишних точек
    job = uuid.uuid4().hex[:8]
    rel_face = f"temp/face_{job}.jpg"
    rel_mp3 = f"temp/audio_{job}.mp3"
    rel_wav = f"temp/audio_{job}.wav"
    rel_out = f"temp/raw_{job}.mp4"
    mp3_abs = os.path.join(W2L_DIR, rel_mp3)
    wav_abs = os.path.join(W2L_DIR, rel_wav)
    out_abs = os.path.join(W2L_DIR, rel_out)
    final_path = os.path.join(W2L_DIR, f"temp/final_{job}.mp4")
    to_clean = [os.path.join(W2L_DIR, rel_face), mp3_abs, wav_abs, out_abs, final_path, final_path + ".log"]

    try:
        with open(os.path.join(W2L_DIR, rel_face), "wb") as f:
            f.write(prepare_photo_jpeg(photo_bytes))
        with open(mp3_abs, "wb") as f:
            f.write(mp3_bytes)

        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", mp3_abs, "-ac", "1", "-ar", "16000", wav_abs],
            check=True, capture_output=True,
        )

        cmd = [
            W2L_PYTHON, "inference.py",
            "--checkpoint_path", "checkpoints/wav2lip_gan.pth",
            "--face", rel_face,
            "--audio", rel_wav,
            "--outfile", rel_out,
            "--static", "True",          # одна фотография вместо видео
            "--fps", str(W2L_FPS),
            "--pads", "0", "10", "0", "0",  # чуть захватываем подбородок
            "--nosmooth",
            "--face_det_batch_size", "4",
            "--wav2lip_batch_size", "64",
        ]
        proc = subprocess.run(cmd, cwd=W2L_DIR, capture_output=True, text=True, timeout=W2L_TIMEOUT)
        if proc.returncode != 0 or not os.path.exists(out_abs):
            tail = (proc.stderr or proc.stdout or "").strip()[-700:]
            raise RuntimeError(f"Wav2Lip завершился с ошибкой:\n{tail}")

        # Добавляем моргание и движения головы (если что-то пойдёт не так, останется видео без них)
        made = False
        if blink or motion > 0:
            try:
                animate_video(out_abs, wav_abs, mp3_abs, final_path, face_box, motion, blink, eye_dx, eye_dy)
                made = os.path.exists(final_path)
            except Exception:
                traceback.print_exc()

        # Видео от Wav2Lip браузер не играет: пережимаем в h264 + aac
        if not made:
            recode = subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", out_abs,
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", final_path],
                capture_output=True,
            )
            made = recode.returncode == 0 and os.path.exists(final_path)

        with open(final_path if made else out_abs, "rb") as f:
            return f.read()
    finally:
        for p in to_clean:
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass


def get_avatar_photo():
    if st.session_state.get("avatar_photo"):
        return st.session_state.avatar_photo
    if os.path.exists(DEFAULT_AVATAR_PATH):
        with open(DEFAULT_AVATAR_PATH, "rb") as f:
            return f.read()
    return None


# ============================================================
# CSS & SESSION STATE
# ============================================================
try:
    with open("style.css", "r", encoding="utf-8") as css_file:
        st.markdown(f"<style>{css_file.read()}</style>", unsafe_allow_html=True)
except FileNotFoundError:
    pass

# Кнопка показа/скрытия боковой панели должна быть видна всегда (style.css мог спрятать шапку)
st.markdown(
    """
<style>
html body header[data-testid="stHeader"] {
    display: block !important;
    visibility: visible !important;
    background: transparent !important;
}
html body [data-testid="stSidebarCollapsedControl"],
html body [data-testid="collapsedControl"],
html body [data-testid="stExpandSidebarButton"],
html body [data-testid="stSidebarCollapseButton"] {
    display: flex !important;
    visibility: visible !important;
    opacity: 1 !important;
    z-index: 999999 !important;
}
</style>
""",
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "current_tab" not in st.session_state:
    st.session_state.current_tab = "rag"
if "last_audio_hash" not in st.session_state:
    st.session_state.last_audio_hash = None
if "last_processed" not in st.session_state:
    st.session_state.last_processed = None
if "avatar_photo" not in st.session_state:
    st.session_state.avatar_photo = None
if "pending_video" not in st.session_state:
    st.session_state.pending_video = None  # индекс сообщения, для которого ещё делается видео

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("## 🤖 RAG - лаба")
    if st.button("➕ Новый чат", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_processed = None
        st.session_state.pending_video = None
        st.rerun()

    st.markdown("---")
    if st.button("💬 Чат с RAG", use_container_width=True):
        st.session_state.current_tab = "rag"
        st.rerun()
    if st.button("📸 Распознавание фото", use_container_width=True):
        st.session_state.current_tab = "yolo"
        st.rerun()
    if st.button("📚 Поиск по лекциям", use_container_width=True):
        st.session_state.current_tab = "search"
        st.rerun()

    st.markdown("---")
    if st.button("📈 Анализ курса криптовалют", use_container_width=True):
        st.session_state.current_tab = "crypto"
        st.rerun()

    if st.button("🗑 Очистить историю", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_processed = None
        st.session_state.pending_video = None
        st.rerun()

    st.markdown("---")
    top_k = st.slider("Top-K", 1, 10, TOP_K_DEFAULT)

    st.markdown("---")
    st.markdown("### 💬 Что отвечать")
    answer_mode = st.selectbox(
        "Режим",
        MODES,
        help="Авто: лекции, погода, время, интернет и обычный разговор выбираются по вопросу. "
             "Только лекции: как раньше. Без лекций: лекции не используются.",
    )
    default_city = st.text_input("Город для погоды по умолчанию", value=DEFAULT_CITY)
    use_web = st.toggle("Искать в интернете", value=True)

    st.markdown("---")
    st.markdown("### 🧑 Говорящий аватар (Wav2Lip)")
    use_avatar = st.toggle("Показывать аватар", value=False)
    uploaded_photo = st.file_uploader("Твоё фото (лицо анфас)", type=["jpg", "jpeg", "png"], key="avatar_uploader")
    if uploaded_photo is not None:
        st.session_state.avatar_photo = uploaded_photo.getvalue()

    _missing = wav2lip_missing()
    photo_now = get_avatar_photo()
    preview_box = st.container()  # сюда ниже попадёт фото с метками глаз

    with st.expander("Моргание и движение головы"):
        blink_on = st.toggle("Моргать", value=True)
        motion_pct = st.slider("Движение головы", 0, 100, 60)
        eye_dy = st.slider("Глаза: выше / ниже", -10, 10, 0) / 100
        eye_dx = st.slider("Глаза: ближе / дальше", -10, 10, 0) / 100

    face_box = None
    if photo_now:
        if not _missing:
            with st.spinner("Ищу лицо на фото..."):
                face_box = get_face_box(photo_now)
        with preview_box:
            show_image(make_eye_preview(photo_now, face_box, eye_dx, eye_dy), width=200)
            st.caption("Красные овалы должны лежать на глазах. Если нет, подвинь ползунки «Глаза».")

    if _missing:
        st.warning("Wav2Lip не готов, не хватает:\n\n- " + "\n- ".join(_missing))
    else:
        st.success("Wav2Lip готов")

if st.session_state.current_tab == "crypto":
    render_crypto()
    st.stop()

# ============================================================
# RAG CHAT
# ============================================================
if st.session_state.current_tab == "rag":
    if not st.session_state.messages:
        st.markdown(
            """<div class="welcome-screen"><h1>Чем я могу помочь?</h1>
<p>Спросите про лекции, погоду или о чём угодно.</p></div>""",
            unsafe_allow_html=True,
        )

    # 1. История: аватар (если есть) -> текст -> голос
    for i, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            if msg.get("video"):
                render_video(msg["video"])
            st.markdown(msg["content"])
            if msg.get("source"):
                st.caption(msg["source"])
            for link in msg.get("links") or []:
                if link.get("url"):
                    st.markdown(f"- [{link.get('title') or link['url']}]({link['url']})")
            if msg.get("audio"):
                render_audio(msg["audio"])
            if st.session_state.pending_video == i:
                st.info("⏳ Wav2Lip оживляет фото, это занимает несколько минут. "
                        "Голос уже можно слушать. Пока идёт генерация, ничего не нажимай.")
            if msg.get("note"):
                st.warning(msg["note"])

    # 2. Ввод
    col_mic, col_text = st.columns([1, 15])
    with col_mic:
        recorded = audio_recorder(text="", icon_size="2x", key="mic")
        if recorded:
            h = hash(recorded)
            if h != st.session_state.last_audio_hash:
                with st.spinner("Слушаю..."):
                    text = transcribe_audio(recorded)
                    st.session_state.last_audio_hash = h
                    if text:
                        st.session_state.messages.append({"role": "user", "content": f"🎤 {text}"})
                        st.session_state.last_processed = None
                        st.rerun()

    with col_text:
        if prompt := st.chat_input("Спросите что-нибудь..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            st.session_state.last_processed = None
            st.rerun()

    # 3. Ответ: сначала текст и голос (быстро)
    if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
        query = st.session_state.messages[-1]["content"].replace("🎤 ", "").strip()
        marker = (len(st.session_state.messages), query)

        if st.session_state.last_processed != marker:
            st.session_state.last_processed = marker
            with st.chat_message("assistant"):
                try:
                    with st.spinner("Думаю..."):
                        result = answer_question(
                            query, answer_mode, top_k, default_city, use_web,
                            history=st.session_state.messages[:-1],
                        )
                    ans = result["text"]
                    st.markdown(ans)
                    st.caption(result["source"])

                    with st.spinner("Генерирую голос..."):
                        audio_bytes = generate_audio(ans)

                    note = None
                    if not audio_bytes:
                        note = "⚠️ Файл озвучки не создался."

                    st.session_state.messages.append(
                        {
                            "role": "assistant", "content": ans, "audio": audio_bytes, "video": None,
                            "note": note, "source": result["source"], "links": result["links"],
                        }
                    )

                    # Видео с аватаром делаем отдельным шагом, чтобы текст и голос появились сразу
                    if use_avatar and audio_bytes:
                        st.session_state.pending_video = len(st.session_state.messages) - 1

                    st.rerun()
                except Exception as e:
                    st.error(f"Ошибка: {e}")

    # 4. Аватар через Wav2Lip (медленный шаг)
    pending = st.session_state.pending_video
    if pending is not None:
        if pending >= len(st.session_state.messages):
            st.session_state.pending_video = None
        else:
            msg = st.session_state.messages[pending]
            photo = get_avatar_photo()
            if photo is None:
                msg["note"] = "⚠️ Загрузи своё фото в боковой панели, чтобы появился аватар."
            else:
                try:
                    with st.spinner("Wav2Lip оживляет фото..."):
                        msg["video"] = make_wav2lip_video(
                            photo, msg["audio"],
                            face_box=get_face_box(photo),
                            motion=motion_pct / 100,
                            blink=blink_on,
                            eye_dx=eye_dx,
                            eye_dy=eye_dy,
                        )
                except Exception as e:
                    traceback.print_exc()
                    msg["note"] = f"⚠️ Не удалось сделать аватар: {e}"
            st.session_state.pending_video = None
            st.rerun()

# ============================================================
# OTHER TABS
# ============================================================
elif st.session_state.current_tab == "yolo":
    st.subheader("📸 Распознавание объектов")
    file = st.file_uploader("Загрузите фото", type=["jpg", "jpeg", "png"])
    if file:
        img = Image.open(file).convert("RGB")
        show_image(img)
        if st.button("Распознать", type="primary"):
            with st.spinner("YOLO анализирует..."):
                model = load_yolo()
                res = model(np.array(img))[0].plot()
                show_image(cv2.cvtColor(res, cv2.COLOR_BGR2RGB))

elif st.session_state.current_tab == "search":
    st.subheader("📚 Поиск по лекциям")
    sq = st.text_input("Введите запрос...")
    if sq:
        with st.spinner("Ищу..."):
            res = retrieve_context(sq, k=top_k)
            for i, (t, n, c, d) in enumerate(res, 1):
                with st.expander(f"Результат {i}: {t} (чанк {n})"):
                    st.write(c)