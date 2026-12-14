"""Studio 05 — Automation, Batch Scale & Multi-Channel Growth Hub (Pro v6)
- Kaggle T4 & Colab Disk-Safe Engine (1-Model-at-a-Time VRAM + Disk Guard + Offline Drive Cache Load)
- Colab Native Drive Mount + Kaggle Localhost OAuth (Syncs with Existing AI_Studio_Master_Hub)
- Smart Single-Fallback Public Tunnel (Gradio Live -> Cloudflare -> Pinggy)
- T4 FP16 Fix, Smart Center-Crop (Zero Face Stretch), 30fps CRF-18 Export, Broadcast Audio Mastering & Auto-Wrapped Regional Poster Badges
- 1-Click Presets for All 5 AI Influencers (Riya, Maya, Alina, Kiara, Zara) + Studio 00 Direct Script & Calendar Batch Loader
"""
import os, gc, re, csv, json, glob, shutil, zipfile, traceback, subprocess, datetime, time, asyncio, select, textwrap
import warnings
warnings.filterwarnings("ignore")

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

IS_KAGGLE = os.path.isdir("/kaggle/working")
_HUB_BASE = "/kaggle/working/AI_Studio_Master_Hub" if IS_KAGGLE else os.path.abspath("AI_Studio_Master_Hub")
os.environ["HF_HOME"] = os.path.join(_HUB_BASE, "99_model_cache")
os.makedirs(os.environ["HF_HOME"], exist_ok=True)

try:
    from transformers import logging as _hf_logging
    _hf_logging.set_verbosity_error()
except Exception:
    pass

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance
import gradio as gr

try:
    import torch
except Exception:
    torch = None

# ------------------------------------------------------------------ Shared Master Hub Paths
HUB = _HUB_BASE
SUBFOLDERS = {
    "faces": "00_reference_faces",
    "ref_voices": "00_reference_voices",
    "scripts": "01_scripts",
    "prompts": "02_visual_prompts",
    "voices": "02_voices",
    "images": "03_images",
    "raw_videos": "04_raw_videos",
    "music": "05_music",
    "captions": "06_captions_hashtags",
    "exports": "07_final_exports",
    "cache": "99_model_cache",
}
for _f in SUBFOLDERS.values():
    os.makedirs(os.path.join(HUB, _f), exist_ok=True)

GATED_MODELS = {
    "black-forest-labs/FLUX.1-schnell",
    "black-forest-labs/FLUX.1-dev",
}
RUNTIME_AUTH = {"hf_token": ""}

def _clean_token(tok):
    t = (tok or "").strip()
    return t if t.startswith("hf_") else ""

def set_hf_token(tok):
    t = _clean_token(tok)
    RUNTIME_AUTH["hf_token"] = t
    if t:
        os.environ["HF_TOKEN"] = t
        return f"✅ Session HF Token active ({t[:7]}...{t[-4:]}). Note: Drive-cached FLUX models work without any token!"
    os.environ.pop("HF_TOKEN", None)
    return "⚪ Token empty — Drive-cached FLUX & all public models load directly without any token."

def _token_for(model_id):
    if model_id in GATED_MODELS:
        return RUNTIME_AUTH["hf_token"] or _clean_token(os.environ.get("HF_TOKEN", "")) or None
    return None

def _is_model_cached_locally(model_id):
    folder_name = "models--" + model_id.replace("/", "--")
    base = os.path.join(HUB, SUBFOLDERS["cache"], "hub", folder_name)
    if os.path.exists(os.path.join(base, "model_index.json")) or os.path.exists(os.path.join(base, "config.json")):
        return True
    snap_root = os.path.join(base, "snapshots")
    if os.path.isdir(snap_root):
        for snap in os.listdir(snap_root):
            sp = os.path.join(snap_root, snap)
            if os.path.isdir(sp) and any(os.scandir(sp)):
                return True
    if os.path.isdir(os.path.join(base, "snap")) and any(os.scandir(os.path.join(base, "snap"))):
        return True
    return False

def _ts():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

def _err():
    return f"❌ Error Details:\n{traceback.format_exc()}"

def disk_status():
    try:
        target = "/kaggle/working" if IS_KAGGLE else os.getcwd()
        total, used, free = shutil.disk_usage(target)
        return f"💾 Disk: {used/1e9:.1f}/{total/1e9:.1f} GB used ({free/1e9:.1f} GB free)"
    except Exception:
        return "💾 Disk: unknown"

# ------------------------------------------------------------------ Google Drive Live Sync (Colab Native + Kaggle OAuth)
DRIVE = {"mode": None, "gauth": None, "drive": None, "root_id": None, "ids": {}, "colab_dir": None}
SECRETS_PATH = "/kaggle/working/client_secrets.json" if IS_KAGGLE else "client_secrets.json"

def _find_secrets():
    if os.path.exists(SECRETS_PATH):
        return SECRETS_PATH
    for p in glob.glob("/kaggle/input/**/client_secrets*.json", recursive=True):
        shutil.copy(p, SECRETS_PATH)
        return SECRETS_PATH
    return None

def drive_status():
    if DRIVE["mode"] == "colab":
        return "✅ Google Drive Sync: CONNECTED via Colab Native Mount (/content/drive/MyDrive/AI_Studio_Master_Hub)"
    if DRIVE["drive"]:
        return "✅ Google Drive Sync: LIVE CONNECTED (AI_Studio_Master_Hub)"
    return "⚪ Storage Mode: Local Hub + Direct Download (Connect Google Drive below to load Studio 00/01 assets & cached models)"

def drive_connect_colab_native():
    try:
        if os.path.isdir("/content/drive/MyDrive"):
            cdir = "/content/drive/MyDrive/AI_Studio_Master_Hub"
            for sub in SUBFOLDERS.values():
                os.makedirs(os.path.join(cdir, sub), exist_ok=True)
            DRIVE["mode"] = "colab"
            DRIVE["colab_dir"] = cdir
            pulled = _pull_small_assets_from_drive()
            faces = list_hub_files("faces")
            scripts = list_hub_files("scripts")
            captions = list_hub_files("captions")
            music = list_hub_files("music")
            return (
                f"✅ Colab Drive Connected! Existing AI_Studio_Master_Hub synced ({pulled} assets loaded).",
                drive_status(),
                gr.update(choices=faces, value=faces[0]),
                gr.update(choices=scripts, value=scripts[0]),
                gr.update(choices=captions, value=captions[0]),
                gr.update(choices=music, value=music[0]),
                gr.update(choices=music, value=music[0]),
            )
        return (
            "ℹ️ Colab par pehle notebook cell me `from google.colab import drive; drive.mount('/content/drive')` chalayein, ya neeche Step 1 & 2 se OAuth connect karein.",
            drive_status(),
            gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
        )
    except Exception:
        return _err(), drive_status(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()

def drive_step1(upload):
    try:
        from pydrive2.auth import GoogleAuth
        if upload is not None:
            shutil.copy(upload if isinstance(upload, str) else upload.name, SECRETS_PATH)
        path = _find_secrets()
        if not path:
            return "❌ Pehle `client_secrets.json` upload karein (ya Kaggle Dataset me attach karein)."
        gauth = GoogleAuth(settings={
            "client_config_backend": "file",
            "client_config_file": path,
            "oauth_scope": ["https://www.googleapis.com/auth/drive"],
            "get_refresh_token": True,
        })
        gauth.GetFlow()
        gauth.flow.redirect_uri = "http://localhost"
        url = gauth.GetAuthUrl()
        DRIVE["gauth"] = gauth
        return (
            f"1. **[Is Link par Click Karke Google Sign-In Karein]({url})**\n"
            f"2. Allow dabane ke baad browser me page load nahi hoga ('localhost refused to connect')—**browser ke address bar se poora URL copy karke** neeche Step 2 box me paste karein."
        )
    except Exception:
        return _err()

def _get_or_create(drive, title, parent=None):
    q = f"title='{title}' and mimeType='application/vnd.google-apps.folder' and trashed=false"
    q += f" and '{parent}' in parents" if parent else " and 'root' in parents"
    found = drive.ListFile({"q": q}).GetList()
    if found:
        return found[0]["id"]
    meta = {"title": title, "mimeType": "application/vnd.google-apps.folder"}
    if parent:
        meta["parents"] = [{"id": parent}]
    f = drive.CreateFile(meta); f.Upload()
    return f["id"]

def _list_children(parent):
    return DRIVE["drive"].ListFile({"q": f"'{parent}' in parents and trashed=false"}).GetList()

def _pull_small_assets_from_drive():
    if DRIVE["mode"] == "colab" and DRIVE["colab_dir"]:
        n = 0
        for key in ["faces", "ref_voices", "scripts", "prompts", "voices", "music", "captions"]:
            src_dir = os.path.join(DRIVE["colab_dir"], SUBFOLDERS[key])
            dst_dir = os.path.join(HUB, SUBFOLDERS[key])
            for p in glob.glob(os.path.join(src_dir, "*")):
                if os.path.isfile(p):
                    t = os.path.join(dst_dir, os.path.basename(p))
                    if not os.path.exists(t):
                        shutil.copy(p, t); n += 1
        return n
    if not DRIVE["drive"]:
        return 0
    n = 0
    for key in ["faces", "ref_voices", "scripts", "prompts", "voices", "music", "captions"]:
        dest = os.path.join(HUB, SUBFOLDERS[key])
        try:
            for f in _list_children(DRIVE["ids"][key]):
                if f["mimeType"] != "application/vnd.google-apps.folder":
                    t = os.path.join(dest, f["title"])
                    if not os.path.exists(t):
                        f.GetContentFile(t); n += 1
        except Exception:
            pass
    return n

def _upload(path, key):
    f = DRIVE["drive"].CreateFile({"title": os.path.basename(path), "parents": [{"id": DRIVE["ids"][key]}]})
    f.SetContentFile(path); f.Upload()

def save_and_sync(local_path, subfolder_key):
    dest_dir = os.path.join(HUB, SUBFOLDERS[subfolder_key])
    if os.path.dirname(os.path.abspath(local_path)) != os.path.abspath(dest_dir):
        dest = os.path.join(dest_dir, os.path.basename(local_path))
        shutil.copy(local_path, dest); local_path = dest
    note = "💾 Saved locally"
    if DRIVE["mode"] == "colab" and DRIVE["colab_dir"]:
        try:
            c_dest = os.path.join(DRIVE["colab_dir"], SUBFOLDERS[subfolder_key], os.path.basename(local_path))
            shutil.copy(local_path, c_dest); note += " + ☁️ synced to Colab Drive"
        except Exception as e:
            note += f" (Drive sync note: {e})"
    elif DRIVE["drive"]:
        try:
            _upload(local_path, subfolder_key); note += " + ☁️ synced to Drive"
        except Exception as e:
            note += f" (Drive sync note: {e})"
    return local_path, f"{note}: {local_path}"

def list_hub_files(key):
    folder = os.path.join(HUB, SUBFOLDERS[key])
    files = sorted([os.path.basename(p) for p in glob.glob(os.path.join(folder, "*")) if os.path.isfile(p)], reverse=True)
    return ["None"] + files

def refresh_all_hub_assets():
    pulled = _pull_small_assets_from_drive()
    faces = list_hub_files("faces")
    scripts = list_hub_files("scripts")
    captions = list_hub_files("captions")
    music = list_hub_files("music")
    return (
        f"🔄 Hub refreshed! Pulled {pulled} assets. Faces: {len(faces)-1}, Scripts: {len(scripts)-1}, Calendars/Captions: {len(captions)-1}, BGM: {len(music)-1}.",
        gr.update(choices=faces, value=faces[0]),
        gr.update(choices=scripts, value=scripts[0]),
        gr.update(choices=captions, value=captions[0]),
        gr.update(choices=music, value=music[0]),
        gr.update(choices=music, value=music[0]),
    )

def drive_step2(code_or_url):
    try:
        from pydrive2.drive import GoogleDrive
        if DRIVE["gauth"] is None:
            return "❌ Pehle Step 1 chalayein.", drive_status(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
        raw = (code_or_url or "").strip()
        if "code=" in raw:
            raw = raw.split("code=")[1].split("&")[0]
        if not raw:
            return "❌ Verification URL ya code khali hai.", drive_status(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
        DRIVE["gauth"].Auth(raw)
        drive = GoogleDrive(DRIVE["gauth"])
        root = _get_or_create(drive, "AI_Studio_Master_Hub")
        DRIVE.update(mode="pydrive", drive=drive, root_id=root, ids={k: _get_or_create(drive, v, root) for k, v in SUBFOLDERS.items()})
        n = 0
        for k, v in SUBFOLDERS.items():
            if k == "cache":
                continue
            for p in glob.glob(os.path.join(HUB, v, "*")):
                if os.path.isfile(p):
                    _upload(p, k); n += 1
        pulled = _pull_small_assets_from_drive()
        faces = list_hub_files("faces")
        scripts = list_hub_files("scripts")
        captions = list_hub_files("captions")
        music = list_hub_files("music")
        return (
            f"✅ Connected! Existing AI_Studio_Master_Hub live on Drive. Synced {n} files & pulled {pulled} assets.",
            drive_status(),
            gr.update(choices=faces, value=faces[0] if faces else "None"),
            gr.update(choices=scripts, value=scripts[0] if scripts else "None"),
            gr.update(choices=captions, value=captions[0] if captions else "None"),
            gr.update(choices=music, value=music[0] if music else "None"),
            gr.update(choices=music, value=music[0] if music else "None"),
        )
    except Exception:
        return _err(), drive_status(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()

# ------------------------------------------------------------------ Disk-Safe Model Cache (< 19.5GB)
def _free_local_model_cache(keep_model_ids=None):
    keep_folders = {"models--" + m.replace("/", "--") for m in (keep_model_ids or [])}
    hub_cache = os.path.join(HUB, SUBFOLDERS["cache"], "hub")
    if not os.path.isdir(hub_cache):
        return
    for entry in os.listdir(hub_cache):
        if entry.startswith("models--") and entry not in keep_folders:
            shutil.rmtree(os.path.join(hub_cache, entry), ignore_errors=True)
    for root, _, files in os.walk(hub_cache):
        for fn in files:
            if fn.endswith((".incomplete", ".lock")):
                try:
                    os.remove(os.path.join(root, fn))
                except Exception:
                    pass

def _ensure_disk_space_for(model_id, min_free_gb=15.0):
    try:
        target = "/kaggle/working" if IS_KAGGLE else os.getcwd()
        _, _, free = shutil.disk_usage(target)
        if free / 1e9 < min_free_gb:
            _free_local_model_cache(keep_model_ids=[model_id])
    except Exception:
        pass

def _ensure_model_from_drive(model_id):
    _ensure_disk_space_for(model_id, min_free_gb=15.0)
    folder_name = "models--" + model_id.replace("/", "--")
    local_dir = os.path.join(HUB, SUBFOLDERS["cache"], "hub", folder_name)
    if os.path.isdir(local_dir) and any(os.scandir(local_dir)):
        return
    if DRIVE["mode"] == "colab" and DRIVE["colab_dir"]:
        c_dir = os.path.join(DRIVE["colab_dir"], SUBFOLDERS["cache"], "hub", folder_name)
        if os.path.isdir(c_dir):
            shutil.copytree(c_dir, local_dir, dirs_exist_ok=True)
        return
    if not DRIVE["drive"]:
        return
    try:
        hub_folders = [f for f in _list_children(DRIVE["ids"]["cache"]) if f["title"] == "hub"]
        if not hub_folders:
            return
        model_folders = [f for f in _list_children(hub_folders[0]["id"]) if f["title"] == folder_name]
        if not model_folders:
            return
        def walk(fid, dest):
            os.makedirs(dest, exist_ok=True)
            for f in _list_children(fid):
                t = os.path.join(dest, f["title"])
                if f["mimeType"] == "application/vnd.google-apps.folder":
                    walk(f["id"], t)
                elif not os.path.exists(t):
                    f.GetContentFile(t)
        walk(model_folders[0]["id"], local_dir)
    except Exception:
        pass

def _resolve_local_snapshot_or_id(model_id):
    folder_name = "models--" + model_id.replace("/", "--")
    local_dir = os.path.join(HUB, SUBFOLDERS["cache"], "hub", folder_name)
    if os.path.isdir(local_dir) and os.path.exists(os.path.join(local_dir, "model_index.json")):
        return local_dir
    snap_dir = os.path.join(local_dir, "snap")
    if os.path.isdir(snap_dir) and os.path.exists(os.path.join(snap_dir, "model_index.json")):
        return snap_dir
    return model_id

# ------------------------------------------------------------------ GPU & VRAM Manager
current_pipe = None
_PIPES = {}

def gpu_status():
    if torch is None or not torch.cuda.is_available():
        return "🖥️ GPU: CPU Mode | " + disk_status()
    parts = []
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        parts.append(f"GPU{i}: {(total-free)/1e9:.1f}/{total/1e9:.1f}GB")
    return "🖥️ " + " | ".join(parts) + " | " + disk_status()

def clear_vram_and_disk():
    global current_pipe
    try:
        current_pipe = None
        _PIPES.clear()
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
        _free_local_model_cache(keep_model_ids=[])
        return "🧹 VRAM + Temp Cache cleared! " + gpu_status()
    except Exception:
        return _err()

def _use(name, loader):
    global current_pipe
    if name not in _PIPES:
        _PIPES.clear(); current_pipe = None; gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
        _PIPES[name] = loader()
    current_pipe = _PIPES[name]
    return current_pipe

# ------------------------------------------------------------------ Quality & Smart-Crop Helpers (Section B Fixes)
def humanize_spoken_text(raw_text, add_pauses=True):
    txt = re.sub(r"\s+", " ", (raw_text or "").strip())
    if not txt:
        return ""
    if add_pauses:
        txt = re.sub(r"([.!?])\s+", r"\1 ... ", txt)
        for cue in ["dekho", "suniyega", "asli baat", "honestly", "actually", "sacchai yeh hai", "sabse badi baat", "ek minute", "yaar"]:
            txt = re.sub(rf"\b({re.escape(cue)})\b", r"\1...", txt, flags=re.I)
        txt = re.sub(r"\.{4,}", "...", txt)
    return txt.strip()

def humanize_visual_prompt(base_prompt, extra_idea, style_hint):
    parts = [p.strip() for p in [base_prompt, extra_idea] if (p or "").strip()]
    joined = ", ".join(parts)
    if not joined:
        return ""
    real_cues = (
        "candid unedited real-life photo, natural skin pores and fine texture, authentic human emotion, "
        "imperfect natural handheld framing, organic daylight, true-to-life colors, 35mm lens"
    )
    return ", ".join([x for x in [joined, real_cues, (style_hint or "").strip()] if x])

def _smart_crop_pil(im, target_w, target_h):
    """Proportionally crops and resizes images without stretching faces."""
    src_w, src_h = im.size
    target_ratio = target_w / target_h
    src_ratio = src_w / src_h
    if src_ratio > target_ratio:
        new_w = int(src_h * target_ratio)
        left = (src_w - new_w) // 2
        im = im.crop((left, 0, left + new_w, src_h))
    elif src_ratio < target_ratio:
        new_h = int(src_w / target_ratio)
        top = max(0, int((src_h - new_h) * 0.25))
        im = im.crop((0, top, src_w, min(src_h, top + new_h)))
    return im.resize((target_w, target_h), Image.Resampling.LANCZOS)

def _fit_clip_smart_crop(clip, target_w, target_h):
    cw, ch = clip.size
    target_ratio = target_w / target_h
    clip_ratio = cw / ch
    if clip_ratio > target_ratio:
        clip = clip.resize(height=target_h)
        new_w = clip.size[0]
        x1 = max(0, (new_w - target_w) // 2)
        clip = clip.crop(x1=x1, y1=0, x2=x1 + target_w, y2=target_h)
    else:
        clip = clip.resize(width=target_w)
        new_h = clip.size[1]
        y1 = max(0, int((new_h - target_h) * 0.25))
        clip = clip.crop(x1=0, y1=y1, x2=target_w, y2=y1 + target_h)
    return clip

# ------------------------------------------------------------------ 1-Click Presets & Studio 00 Loaders (Section C)
AUTOPILOT_PRESETS = {
    "Custom / Manual Autopilot": None,
    "💃 AI Influencer: Alina Kapoor (Fashion & Lifestyle Reel)": (
        "Alina Kapoor, 23-year-old stylish North Indian woman in pastel chikankari kurti sharing budget fashion styling tips in a sunlit cafe",
        "AI Influencer Talking Reel",
        "9:16 Vertical (1080x1920)",
        "hi-IN-SwaraNeural",
    ),
    "💃 AI Influencer: Riya Verma (Tech, AI & Productivity Reel)": (
        "Riya Verma, 24-year-old confident Indian woman in smart-casual blazer sharing 3 smart AI productivity tools at modern Bangalore desk",
        "AI Influencer Talking Reel",
        "9:16 Vertical (1080x1920)",
        "hi-IN-AnanyaNeural",
    ),
    "💃 AI Influencer: Maya Thapa (Fitness & Morning Routine Reel)": (
        "Maya Thapa, 25-year-old athletic Himalayan-Indian woman sharing 5-minute morning energy routine on a sunlit green balcony",
        "AI Influencer Talking Reel",
        "9:16 Vertical (1080x1920)",
        "hi-IN-SwaraNeural",
    ),
    "💃 AI Influencer: Kiara Mehta (Skincare & Honest Beauty UGC)": (
        "Kiara Mehta, 24-year-old radiant Indian woman sharing honest daily skincare mistakes in bright natural vanity daylight",
        "UGC / Creator Reel (Candid & Viral)",
        "9:16 Vertical (1080x1920)",
        "hi-IN-AnanyaNeural",
    ),
    "💃 AI Influencer: Zara Khan (Travel & Street Food Diaries)": (
        "Zara Khan, 25-year-old expressive Indian creator exploring hidden heritage street food at golden hour",
        "UGC / Creator Reel (Candid & Viral)",
        "9:16 Vertical (1080x1920)",
        "hi-IN-SwaraNeural",
    ),
    "📽️ Documentary / Mystery Story (16:9 YouTube)": (
        "Bharat ke sabse rahasyamayi itihas aur anokhi khoj ki asli kahani",
        "Documentary / Storytelling Video",
        "16:9 Horizontal (1920x1080)",
        "hi-IN-MadhurNeural",
    ),
}

def apply_autopilot_preset(preset_name):
    cfg = AUTOPILOT_PRESETS.get(preset_name)
    if not cfg:
        return gr.update(), gr.update(), gr.update(), gr.update()
    return cfg[0], cfg[1], cfg[2], cfg[3]

def load_studio00_calendar_to_batch(csv_filename):
    if not csv_filename or csv_filename == "None":
        return "", "❌ Pehle Studio 00 ka schedule CSV file chunein."
    p = os.path.join(HUB, SUBFOLDERS["captions"], csv_filename)
    if not os.path.exists(p):
        return "", "❌ File nahi mili."
    if p.lower().endswith(".csv"):
        ideas = []
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            for row in reader:
                idea = row.get("Topic Idea") or row.get("Topic / Action") or ""
                if idea.strip():
                    ideas.append(idea.strip())
        if ideas:
            return "\n".join(ideas[:12]), f"✅ '{csv_filename}' se {min(12, len(ideas))} topics Batch Queue me load ho gaye hain!"
    with open(p, "r", encoding="utf-8", errors="ignore") as f:
        lines = [l.strip() for l in f.read().splitlines() if l.strip()][:12]
    return "\n".join(lines), f"✅ '{csv_filename}' se lines load ho gayi hain!"

# ------------------------------------------------------------------ Shared Image, TTS & Render Engines (T4 FP16 + Offline Cache)
IMAGE_MODELS = [
    "SG161222/RealVisXL_V5.0 (Ultra-Real Human + Face Lock)",
    "black-forest-labs/FLUX.1-dev (Heavy Cinema & Max Detail)",
    "black-forest-labs/FLUX.1-schnell (Fast 4-8 Step Detail)",
    "ByteDance/SDXL-Lightning (Ultra-Fast 4-Step Engine)",
]

ASPECT_RATIOS = {
    "9:16 Vertical (Reels / Shorts — 768x1344)": (768, 1344),
    "16:9 Horizontal (YouTube Long — 1344x768)": (1344, 768),
    "1:1 Square (Instagram Post — 1024x1024)": (1024, 1024),
    "4:5 Portrait (Instagram Feed — 896x1152)": (896, 1152),
}

def _load_realvis(use_ip_adapter=False):
    _ensure_model_from_drive("SG161222/RealVisXL_V5.0")
    from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler
    local_only = _is_model_cached_locally("SG161222/RealVisXL_V5.0")
    pipe = StableDiffusionXLPipeline.from_pretrained(
        "SG161222/RealVisXL_V5.0",
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
        token=None,
        local_files_only=local_only,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
    if use_ip_adapter:
        try:
            _ensure_model_from_drive("h94/IP-Adapter")
            pipe.load_ip_adapter("h94/IP-Adapter", subfolder="sdxl_models", weight_name="ip-adapter-plus-face_sdxl_vit-h.safetensors")
        except Exception:
            pass
    pipe.enable_model_cpu_offload()
    pipe.enable_vae_tiling()
    return pipe

def _load_sdxl_lightning():
    _ensure_model_from_drive("SG161222/RealVisXL_V5.0")
    _ensure_model_from_drive("ByteDance/SDXL-Lightning")
    from diffusers import StableDiffusionXLPipeline, EulerDiscreteScheduler
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    local_only = _is_model_cached_locally("SG161222/RealVisXL_V5.0")
    pipe = StableDiffusionXLPipeline.from_pretrained(
        "SG161222/RealVisXL_V5.0",
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
        token=None,
        local_files_only=local_only,
    )
    ckpt = hf_hub_download("ByteDance/SDXL-Lightning", "sdxl_lightning_4step_unet.safetensors", token=None)
    pipe.unet.load_state_dict(load_file(ckpt, device="cpu"))
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
    pipe.enable_model_cpu_offload()
    pipe.enable_vae_tiling()
    return pipe

def _load_flux_schnell():
    _ensure_model_from_drive("black-forest-labs/FLUX.1-schnell")
    src = _resolve_local_snapshot_or_id("black-forest-labs/FLUX.1-schnell")
    local_only = _is_model_cached_locally("black-forest-labs/FLUX.1-schnell")
    from diffusers import FluxPipeline
    pipe = FluxPipeline.from_pretrained(
        src,
        torch_dtype=torch.float16,
        token=_token_for("black-forest-labs/FLUX.1-schnell"),
        local_files_only=local_only,
    )
    pipe.enable_sequential_cpu_offload()
    pipe.vae.enable_tiling()
    return pipe

def _load_flux_dev():
    _ensure_model_from_drive("black-forest-labs/FLUX.1-dev")
    src = _resolve_local_snapshot_or_id("black-forest-labs/FLUX.1-dev")
    local_only = _is_model_cached_locally("black-forest-labs/FLUX.1-dev")
    from diffusers import FluxPipeline
    pipe = FluxPipeline.from_pretrained(
        src,
        torch_dtype=torch.float16,
        token=_token_for("black-forest-labs/FLUX.1-dev"),
        local_files_only=local_only,
    )
    pipe.enable_sequential_cpu_offload()
    pipe.vae.enable_tiling()
    return pipe

def _run_image_engine(full_prompt, aspect, model_choice, ref_face_path=None, face_strength=0.68, steps=25, seed=-1):
    w, h = ASPECT_RATIOS[aspect]
    gen = torch.Generator(device="cpu").manual_seed(int(seed)) if (torch is not None and int(seed) >= 0) else None
    if "FLUX.1-dev" in model_choice:
        pipe = _use("img:flux_dev", _load_flux_dev)
        img = pipe(prompt=full_prompt, width=w, height=h, num_inference_steps=max(20, int(steps)), guidance_scale=3.5, max_sequence_length=512, generator=gen).images[0]
    elif "FLUX.1-schnell" in model_choice:
        pipe = _use("img:flux_schnell", _load_flux_schnell)
        img = pipe(prompt=full_prompt, width=w, height=h, num_inference_steps=max(4, min(12, int(steps))), guidance_scale=0.0, max_sequence_length=256, generator=gen).images[0]
    elif "SDXL-Lightning" in model_choice:
        pipe = _use("img:lightning", _load_sdxl_lightning)
        img = pipe(prompt=full_prompt, width=w, height=h, num_inference_steps=4, guidance_scale=0.0, generator=gen).images[0]
    else:
        use_ipa = ref_face_path is not None
        pipe = _use(f"img:realvis:{use_ipa}", lambda: _load_realvis(use_ipa))
        neg = "plastic skin, waxy, airbrushed, fake cgi, deformed face, extra fingers, blurry, watermark"
        kw = dict(prompt=full_prompt, negative_prompt=neg, width=w, height=h, num_inference_steps=int(steps), guidance_scale=5.5, generator=gen)
        if use_ipa and hasattr(pipe, "set_ip_adapter_scale"):
            pipe.set_ip_adapter_scale(float(face_strength))
            kw["ip_adapter_image"] = Image.open(ref_face_path).convert("RGB")
        img = pipe(**kw).images[0]
    out = os.path.join(HUB, SUBFOLDERS["images"], f"img_{_ts()}.png")
    img.save(out, optimize=True)
    return save_and_sync(out, "images")

def _tts_to_file(text_in, voice_name, rate_str="-2%", pitch_str="-1Hz", add_pauses=True):
    txt = humanize_spoken_text(text_in, add_pauses=add_pauses)
    out_mp3 = os.path.join(HUB, SUBFOLDERS["voices"], f"voice_{_ts()}.mp3")
    import edge_tts
    async def _run():
        comm = edge_tts.Communicate(txt, voice=voice_name, rate=rate_str, pitch=pitch_str)
        await comm.save(out_mp3)
    asyncio.run(_run())
    # Broadcast loudness mastering (-15.5 dBFS)
    try:
        from pydub import AudioSegment
        seg = AudioSegment.from_file(out_mp3)
        if seg.dBFS != float("-inf"):
            seg = seg.apply_gain(max(-12.0, min(16.0, -15.5 - seg.dBFS)))
            seg.export(out_mp3, format="mp3", bitrate="320k")
    except Exception:
        pass
    return save_and_sync(out_mp3, "voices")

def _transcribe_srt(audio_path, srt_path):
    from faster_whisper import WhisperModel
    device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
    model = WhisperModel("small", device=device, compute_type="float16" if device == "cuda" else "int8")
    segments, _ = model.transcribe(audio_path, word_timestamps=True)
    def fmt(t):
        h = int(t // 3600); m = int((t % 3600) // 60); s = int(t % 60); ms = int((t - int(t)) * 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
    idx = 1
    with open(srt_path, "w", encoding="utf-8") as f:
        for seg in segments:
            if getattr(seg, "words", None):
                words = list(seg.words)
                for i in range(0, len(words), 3):
                    chunk = words[i:i + 3]
                    txt = " ".join(w.word.strip() for w in chunk).strip()
                    if txt:
                        f.write(f"{idx}\n{fmt(chunk[0].start)} --> {fmt(chunk[-1].end)}\n{txt}\n\n"); idx += 1
            else:
                f.write(f"{idx}\n{fmt(seg.start)} --> {fmt(seg.end)}\n{seg.text.strip()}\n\n"); idx += 1

def _render_timeline_mp4(media_paths, voice_path=None, music_path=None, bgm_vol=0.20, aspect_out="9:16 Vertical (1080x1920)", ken_burns=True, burn_subs=True, prefix="STUDIO05"):
    from moviepy.editor import ImageClip, VideoFileClip, AudioFileClip, CompositeAudioClip, concatenate_videoclips, concatenate_audioclips
    target_w, target_h = (1080, 1920) if "9:16" in aspect_out else (1920, 1080)
    audio_tracks, total_dur = [], 0.0
    if voice_path and os.path.exists(voice_path):
        vc = AudioFileClip(voice_path); audio_tracks.append(vc); total_dur = max(total_dur, vc.duration)
    if music_path and os.path.exists(music_path):
        mc = AudioFileClip(music_path).volumex(float(bgm_vol) * (0.70 if audio_tracks else 1.0))
        if total_dur > 0:
            if mc.duration < total_dur:
                mc = concatenate_audioclips([mc] * (int(total_dur // mc.duration) + 1))
            mc = mc.subclip(0, total_dur)
        else:
            total_dur = mc.duration
        audio_tracks.append(mc)
    if total_dur <= 0:
        total_dur = len(media_paths) * 3.8

    per_clip_dur = max(2.0, total_dur / len(media_paths))
    clips = []
    for idx, (kind, p) in enumerate(media_paths):
        if kind == "vid":
            c = VideoFileClip(p).without_audio()
            if c.duration < per_clip_dur:
                c = concatenate_videoclips([c] * (int(per_clip_dur // c.duration) + 1))
            c = _fit_clip_smart_crop(c.subclip(0, per_clip_dur), target_w, target_h)
        else:
            cropped_im = _smart_crop_pil(Image.open(p).convert("RGB"), target_w, target_h)
            tmp_crop = os.path.join(HUB, SUBFOLDERS["exports"], f"_crop_{idx}_{_ts()}.png")
            cropped_im.save(tmp_crop)
            c = ImageClip(tmp_crop).set_duration(per_clip_dur)
            if ken_burns:
                d = 1 if idx % 2 == 0 else -1
                c = c.resize(lambda t, d=d, dur=per_clip_dur: 1.0 + 0.06 * (t / dur) if d == 1 else 1.06 - 0.06 * (t / dur))
                c = c.crop(x_center=c.size[0]/2, y_center=c.size[1]/2, width=target_w, height=target_h)
        clips.append(c)

    video = concatenate_videoclips(clips, method="compose").subclip(0, total_dur)
    if audio_tracks:
        video = video.set_audio(CompositeAudioClip(audio_tracks))
    raw_out = os.path.join(HUB, SUBFOLDERS["exports"], f"_raw_{_ts()}.mp4")
    final_out = os.path.join(HUB, SUBFOLDERS["exports"], f"{prefix}_1080P_{_ts()}.mp4")
    video.write_videofile(
        raw_out,
        fps=30,
        codec="libx264",
        audio_codec="aac",
        audio_bitrate="256k",
        ffmpeg_params=["-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p"],
        verbose=False,
        logger=None,
    )
    for f_tmp in glob.glob(os.path.join(HUB, SUBFOLDERS["exports"], "_crop_*.png")):
        try:
            os.remove(f_tmp)
        except Exception:
            pass

    if burn_subs and voice_path and os.path.exists(voice_path):
        srt_path = os.path.join(HUB, SUBFOLDERS["exports"], f"_subs_{_ts()}.srt")
        _transcribe_srt(voice_path, srt_path)
        style_str = "FontName=DejaVu Sans,FontSize=22,Bold=1,PrimaryColour=&H0000FFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=2,Shadow=1,Alignment=2,MarginV=95"
        subprocess.run(["ffmpeg", "-y", "-i", raw_out, "-vf", f"subtitles={srt_path}:force_style='{style_str}'", "-c:v", "libx264", "-crf", "18", "-c:a", "copy", final_out], check=True, capture_output=True)
        os.remove(raw_out); os.remove(srt_path)
    else:
        shutil.move(raw_out, final_out)
    return save_and_sync(final_out, "exports")

def _compose_script_and_scenes(idea_text, preset_mode, scene_count):
    t = (idea_text or "").strip()
    n = max(3, min(8, int(scene_count or 4)))
    if "Documentary" in preset_mode:
        lines = [
            f"Dekho, {t} ki asli kahani baahar se jitni simple dikhti hai, andar se utni hi gehri hai.",
            f"Jab aap ground reality dekhte hain, toh pata chalta hai ki iske peeche ek bahut bada reason chhupa hai.",
            f"Aaj is video mein hum step-by-step samjhenge ki {t} kaise kaam karta hai aur iska asli asar kya hai.",
        ]
        style_hint = "cinematic documentary film frame, moody dramatic natural lighting, 35mm film grain, archival realism"
    elif "AI Influencer" in preset_mode:
        lines = [
            f"Yaar ek minute ruko... {t} ke baare mein jo main abhi batane wala hoon, woh koi seedhe nahi batata!",
            f"Maine khud isko test kiya aur honestly result dekh kar main khud hairaan reh gaya.",
            f"Agar aap bhi isko try karna chahte ho, toh comment mein zaroor batana!",
        ]
        style_hint = "front camera smartphone creator shot, candid natural window light, real skin texture, expressive pose"
    else:
        lines = [
            f"Sach bataun toh {t} ek aisi cheez hai jo aapka poora nazariya badal sakti hai.",
            f"Pehle mujhe bhi laga tha ki shayad yeh utna kaam na kare, par jab result dekha toh sab clear ho gaya.",
            f"Video ko save kar lo taaki baad mein kaam aaye!",
        ]
        style_hint = "candid real-life photograph, natural lighting, authentic emotion, 35mm lens"

    spoken = humanize_spoken_text(" ".join(lines), add_pauses=True)
    scenes = [humanize_visual_prompt(f"{t}, scene {i+1}", "", style_hint) for i in range(n)]
    return spoken, scenes

# ================================================================== MODULE 1: 1-CLICK IDEA-TO-VIDEO AUTOPILOT
def run_one_click_autopilot(idea_text, preset_mode, aspect_choice, scenes_count, img_model, voice_name, face_up, face_saved, face_str, bgm_saved, bgm_up, bgm_vol, burn_subs):
    try:
        if not (idea_text or "").strip():
            return "", None, [], "❌ Pehle apna idea ya topic likhein."
        spoken, scenes = _compose_script_and_scenes(idea_text, preset_mode, scenes_count)
        ref_face = (face_up if isinstance(face_up, str) else face_up.name) if face_up is not None else (os.path.join(HUB, SUBFOLDERS["faces"], face_saved) if face_saved and face_saved != "None" else None)
        voice_path, _ = _tts_to_file(spoken, voice_name, rate_str="-2%", pitch_str="-1Hz", add_pauses=True)
        music_path = (bgm_up if isinstance(bgm_up, str) else bgm_up.name) if bgm_up is not None else (os.path.join(HUB, SUBFOLDERS["music"], bgm_saved) if bgm_saved and bgm_saved != "None" else None)

        img_aspect = "9:16 Vertical (Reels / Shorts — 768x1344)" if "9:16" in aspect_choice else "16:9 Horizontal (YouTube Long — 1344x768)"
        steps = 4 if ("Lightning" in img_model or "schnell" in img_model) else 25
        gallery, media_paths = [], []
        for sc in scenes:
            p, _ = _run_image_engine(sc, img_aspect, img_model, ref_face_path=ref_face, face_strength=face_str, steps=steps)
            gallery.append(p)
            media_paths.append(("img", p))

        final_vid, note = _render_timeline_mp4(media_paths, voice_path=voice_path, music_path=music_path, bgm_vol=bgm_vol, aspect_out=aspect_choice, ken_burns=True, burn_subs=burn_subs, prefix="AUTOPILOT")
        return spoken, final_vid, gallery, f"⚡ 1-Click 1080p HD Autopilot Complete! {note}"
    except Exception:
        return "", None, [], _err()

# ================================================================== MODULE 2: BULK REELS & BATCH SERIES FACTORY (Disk-Safe Auto Cleanup)
def run_bulk_reels_factory(ideas_multiline, preset_mode, scenes_per_reel, img_model, voice_name, bgm_saved, bgm_up, bgm_vol, burn_subs, auto_clean_each):
    try:
        ideas = [l.strip() for l in (ideas_multiline or "").splitlines() if l.strip()]
        if not ideas:
            return [], "❌ Har line par 1 video idea likhein (up to 12 ideas)."
        music_path = (bgm_up if isinstance(bgm_up, str) else bgm_up.name) if bgm_up is not None else (os.path.join(HUB, SUBFOLDERS["music"], bgm_saved) if bgm_saved and bgm_saved != "None" else None)
        steps = 4 if ("Lightning" in img_model or "schnell" in img_model) else 22
        batch_outputs, logs = [], []

        for idx, idea in enumerate(ideas[:12], start=1):
            spoken, scenes = _compose_script_and_scenes(idea, preset_mode, scenes_per_reel)
            voice_path, _ = _tts_to_file(spoken, voice_name, rate_str="-2%", pitch_str="-1Hz", add_pauses=True)
            media_paths = []
            for sc in scenes:
                p, _ = _run_image_engine(sc, "9:16 Vertical (Reels / Shorts — 768x1344)", img_model, steps=steps)
                media_paths.append(("img", p))
            vid_p, note = _render_timeline_mp4(media_paths, voice_path=voice_path, music_path=music_path, bgm_vol=bgm_vol, aspect_out="9:16 Vertical (1080x1920)", ken_burns=True, burn_subs=burn_subs, prefix=f"BATCH_{idx:02d}")
            batch_outputs.append(vid_p)
            logs.append(f"✅ [{idx}/{min(len(ideas), 12)}] '{idea[:40]}...' -> {os.path.basename(vid_p)}")
            if auto_clean_each:
                # Remove intermediate scene PNGs & temp voice MP3 once final MP4 is safely exported & synced
                for _, img_p in media_paths:
                    try:
                        if os.path.exists(img_p):
                            os.remove(img_p)
                    except Exception:
                        pass
                try:
                    if voice_path and os.path.exists(voice_path):
                        os.remove(voice_path)
                except Exception:
                    pass
                gc.collect()
                if torch is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()

        return batch_outputs, "\n".join(logs)
    except Exception:
        return [], _err()

# ================================================================== MODULE 3: MULTI-STATE & REGIONAL PROMO BULK GENERATOR (Auto-Wrapped Text + Clean Badge)
INDIAN_STATES_DEFAULT = [
    "Madhya Pradesh",
    "Uttar Pradesh",
    "Rajasthan",
    "Gujarat",
    "Punjab",
    "Haryana",
    "Bihar",
    "Chhattisgarh",
]

def _overlay_brand_badge(img_path, brand_name, state_label, tagline, logo_path=None):
    im = Image.open(img_path).convert("RGBA")
    w, h = im.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    try:
        font_lg = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", max(28, w // 22))
        font_md = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", max(22, w // 32))
    except Exception:
        font_lg = ImageFont.load_default()
        font_md = ImageFont.load_default()

    # Auto-wrap tagline so long lines never clip off the right edge
    wrapped_lines = textwrap.wrap((tagline or "").strip(), width=max(26, w // 20))[:2]
    bottom_h = int(h * (0.20 if len(wrapped_lines) <= 1 else 0.25))

    draw.rectangle([(0, 0), (w, int(h * 0.12))], fill=(9, 11, 16, 185))
    draw.rectangle([(0, h - bottom_h), (w, h)], fill=(9, 11, 16, 210))

    if brand_name:
        draw.text((36, int(h * 0.035)), brand_name.strip(), fill=(251, 191, 36, 255), font=font_lg)
    if state_label:
        draw.text((36, h - bottom_h + 18), f"📍 {state_label}", fill=(251, 191, 36, 255), font=font_lg)
    for idx_l, wl in enumerate(wrapped_lines):
        draw.text((36, h - bottom_h + 62 + idx_l * (max(26, w // 26))), wl, fill=(248, 250, 252, 255), font=font_md)

    if logo_path and os.path.exists(logo_path):
        try:
            lg = Image.open(logo_path).convert("RGBA")
            sz = max(72, w // 9)
            lg = lg.resize((sz, sz), Image.Resampling.LANCZOS)
            overlay.paste(lg, (w - sz - 32, int(h * 0.02)), lg)
        except Exception:
            pass

    combined = Image.alpha_composite(im, overlay).convert("RGB")
    combined.save(img_path, quality=98)
    return img_path

def generate_regional_promo_pack(brand_name, core_offer, visual_scene_idea, selected_states, logo_upload, aspect_ratio, img_model, add_text_overlay):
    try:
        states = selected_states or ["Madhya Pradesh", "Uttar Pradesh", "Rajasthan"]
        offer = (core_offer or "").strip() or "Trusted Community & Service Across India"
        scene = (visual_scene_idea or "").strip() or "Warm smiling Indian family and young professionals in traditional & modern attire, welcoming festive daylight"
        logo_path = (logo_upload if isinstance(logo_upload, str) else logo_upload.name) if logo_upload is not None else None
        steps = 4 if ("Lightning" in img_model or "schnell" in img_model) else 22

        posters, captions_out = [], []
        for st in states:
            full_p = humanize_visual_prompt(
                f"{scene}, cultural warmth of {st} India",
                "",
                "vibrant authentic Indian lifestyle photography, natural warm daylight, crisp high-resolution poster composition",
            )
            p, _ = _run_image_engine(full_p, aspect_ratio, img_model, steps=steps)
            if add_text_overlay:
                _overlay_brand_badge(p, brand_name, st, offer, logo_path=logo_path)
                save_and_sync(p, "images")
            posters.append(p)
            tag_state = re.sub(r"\s+", "", st)
            tag_brand = re.sub(r"\s+", "", brand_name or "Brand")
            captions_out.append(
                f"### 📍 {st} Post Caption:\n"
                f"{brand_name or 'Apna Brand'} ab {st} mein bhi! ✨ {offer}.\n"
                f"Aaj hi judiye aur apni pasand ka sahi match/service paaiye. DM ya link par click karein!\n"
                f"#{tag_brand} #{tag_state} #{tag_state}News #India #TrustedService\n"
            )

        cap_text = "\n".join(captions_out)
        cap_file = os.path.join(HUB, SUBFOLDERS["captions"], f"regional_pack_{_ts()}.txt")
        with open(cap_file, "w", encoding="utf-8") as f:
            f.write(cap_text)
        saved_txt, note = save_and_sync(cap_file, "captions")
        return posters, cap_text, saved_txt, f"🌍 Generated {len(posters)} State Posters & Captions! {note}"
    except Exception:
        return [], "", None, _err()

# ================================================================== MODULE 4: MULTI-CHANNEL GROWTH & SEO PACKAGER
def build_multichannel_seo_pack(topic_or_script, target_lang, cta_goal):
    try:
        t = (topic_or_script or "").strip()
        if not t:
            return "", None, "❌ Topic ya script paste karein."
        short_topic = t[:120].replace("\n", " ")
        cta = (cta_goal or "").strip() or "Comment mein apni rai zaroor likhein aur follow/subscribe karein!"
        tag_base = "#" + re.sub(r"[^a-zA-Z0-9]+", "", short_topic[:22]) if re.sub(r"[^a-zA-Z0-9]+", "", short_topic[:22]) else "#TrendingIndia"

        pack = f"""====================================================
📱 1. INSTAGRAM REELS & CAROUSEL PACK ({target_lang})
====================================================
• Hook Line (First 2s): "Yaar sach bataun toh {short_topic} ke baare mein 90% log yeh galti karte hain..."
• Caption:
Dekho, asli fark tab aata hai jab aap sahi tarika samajhte ho. {short_topic} ki poori baat is reel mein cover ki hai.
👉 {cta}
• Pinned Comment Bait: "Aapka is par kya experience raha hai? Neeche 'YES' ya apni story likho 👇"
• Hashtags: {tag_base} #InstagramReelsIndia #HindiReels #ViralIndia #CreatorIndia #RealTalk

====================================================
🎬 2. YOUTUBE SHORTS PACK
====================================================
• Title (<60 chars): {short_topic[:52]} | Asli Sach!
• Description: {short_topic} — dekhiye poora breakdown sirf 60 seconds mein. {cta}
• Tags: #Shorts #YouTubeShorts #HindiShorts {tag_base}

====================================================
📺 3. YOUTUBE LONG-FORM VIDEO PACK
====================================================
• High-CTR Title Option 1: {short_topic[:55]} — Complete Truth & Step-by-Step Guide
• High-CTR Title Option 2: Why Nobody Tells You This About {short_topic[:42]}
• Description:
Is video mein humne {short_topic} ko bilkul ground reality aur practical examples ke saath samjhaya hai.
Timestamps:
00:00 Hook & Ground Reality
01:15 Asli Kahani / Breakdown
04:30 Practical Takeaways & Conclusion
👉 {cta}

====================================================
📘 4. FACEBOOK & WHATSAPP STATUS COPY
====================================================
• Post Copy: {short_topic} — Ek baar zaroor dekhein aur apno ke saath share karein! {cta}
"""
        out_txt = os.path.join(HUB, SUBFOLDERS["captions"], f"multichannel_seo_{_ts()}.txt")
        with open(out_txt, "w", encoding="utf-8") as f:
            f.write(pack)
        saved_p, note = save_and_sync(out_txt, "captions")
        return pack, saved_p, f"📦 Multi-Channel Growth Pack Ready! {note}"
    except Exception:
        return "", None, _err()

# ================================================================== MODULE 5: MASTER HUB ORGANIZER & CONTENT CALENDAR
def inspect_master_hub():
    lines = [f"🗂️ Master Hub Overview ({HUB}):", disk_status(), drive_status(), ""]
    for k, folder in SUBFOLDERS.items():
        if k == "cache":
            continue
        p = os.path.join(HUB, folder)
        files = [f for f in os.listdir(p) if os.path.isfile(os.path.join(p, f))]
        lines.append(f"  • {folder}: {len(files)} files")
    return "\n".join(lines)

def generate_content_calendar_csv(niche_topic, days_count, start_date_str):
    try:
        niche = (niche_topic or "").strip() or "AI Creator & Lifestyle Growth"
        days = max(7, min(30, int(days_count or 14)))
        try:
            start_dt = datetime.date.fromisoformat((start_date_str or "").strip())
        except Exception:
            start_dt = datetime.date.today()

        formats = ["Instagram UGC Reel (9:16)", "YouTube Short (9:16)", "Instagram Carousel / Poster", "YouTube Long / Documentary (16:9)", "Regional / Dubbed Reel"]
        angles = ["Myth vs Reality Hook", "Behind-the-Scenes Raw Story", "Step-by-Step Practical Tip", "Emotional / Real-Life Case", "Audience Q&A / Poll"]

        csv_path = os.path.join(HUB, SUBFOLDERS["captions"], f"content_calendar_{days}d_{_ts()}.csv")
        preview_rows = []
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Day", "Date", "Platform & Format", "Content Angle", "Topic Idea", "Status"])
            for d in range(days):
                cur_date = (start_dt + datetime.timedelta(days=d)).isoformat()
                fmt = formats[d % len(formats)]
                ang = angles[d % len(angles)]
                idea = f"{niche} — {ang} (Episode {d+1})"
                writer.writerow([f"Day {d+1}", cur_date, fmt, ang, idea, "Planned"])
                if d < 10:
                    preview_rows.append(f"Day {d+1} ({cur_date}) | {fmt} | {idea}")

        saved_csv, note = save_and_sync(csv_path, "captions")
        return "\n".join(preview_rows) + f"\n\n... ({days} days total exported to CSV)", saved_csv, f"📅 {days}-Day Content Calendar Ready! {note}"
    except Exception:
        return "", None, _err()

def export_hub_backup_zip():
    try:
        out_zip = os.path.join(os.path.dirname(HUB), f"AI_Studio_Master_Hub_Backup_{_ts()}.zip")
        with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            for root, _, files in os.walk(HUB):
                if "99_model_cache" in root:
                    continue
                for fn in files:
                    full = os.path.join(root, fn)
                    zf.write(full, os.path.relpath(full, os.path.dirname(HUB)))
        return out_zip, f"📦 Clean Hub Backup ZIP ready (excluding heavy model cache): {out_zip}"
    except Exception:
        return None, _err()

# ------------------------------------------------------------------ Dark Gold Pro UI (Beginner Easy + Full Advanced Controls)
CSS = """
:root, .dark, body, html, gradio-app, .gradio-container, .main, .wrap, .contain {
  --body-background-fill:#090b10 !important; --background-fill-primary:#111622 !important;
  --background-fill-secondary:#111622 !important; --block-background-fill:#111622 !important;
  --block-border-color:#243049 !important; --input-background-fill:#182030 !important;
  --input-border-color:#2d3b59 !important; --body-text-color:#f8fafc !important;
  --block-label-text-color:#fbbf24 !important; --block-title-text-color:#fbbf24 !important;
  --button-primary-background-fill:#f59e0b !important; --button-primary-text-color:#000000 !important;
  --button-secondary-background-fill:#182030 !important; --button-secondary-text-color:#f8fafc !important;
  background-color:#090b10 !important; color:#f8fafc !important;
}
.gradio-container .block, .gradio-container .form, .gradio-container .panel, .gradio-container .tabitem { background:#111622 !important; border-color:#243049 !important; color:#f8fafc !important; }
.gradio-container input, .gradio-container textarea, .gradio-container select { background:#182030 !important; color:#f8fafc !important; border-color:#2d3b59 !important; }
.gradio-container label span, .gradio-container .label-wrap span { color:#fbbf24 !important; font-weight:600 !important; }
.gradio-container button.primary { background:#f59e0b !important; color:#000000 !important; font-weight:700 !important; }
.gradio-container button.secondary { background:#182030 !important; color:#f8fafc !important; border:1px solid #2d3b59 !important; }
.gradio-container .tab-nav button.selected { background:#182030 !important; color:#fbbf24 !important; border-bottom:2px solid #f59e0b !important; }
.gradio-container input[type="checkbox"], .gradio-container input[type="radio"] { appearance: auto !important; -webkit-appearance: checkbox !important; accent-color:#f59e0b !important; width:18px !important; height:18px !important; }
#hdr h1 { color:#fbbf24 !important; margin:0; }
"""

def _studio_theme():
    return gr.themes.Base(primary_hue="amber", neutral_hue="slate").set(
        body_background_fill="#090b10", body_background_fill_dark="#090b10",
        background_fill_primary="#111622", background_fill_primary_dark="#111622",
        block_background_fill="#111622", block_background_fill_dark="#111622",
        input_background_fill="#182030", input_background_fill_dark="#182030",
        body_text_color="#f8fafc", body_text_color_dark="#f8fafc",
        block_label_text_color="#fbbf24", block_label_text_color_dark="#fbbf24",
        button_primary_background_fill="#f59e0b", button_primary_background_fill_dark="#f59e0b",
        button_primary_text_color="#000000", button_primary_text_color_dark="#000000",
    )

def build_ui():
    theme = _studio_theme()
    import inspect
    kw = {"title": "Studio 05 — Automation, Batch Scale & Multi-Channel Growth Hub (Pro v6)"}
    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    if "theme" in blocks_params: kw["theme"] = theme
    if "css" in blocks_params: kw["css"] = CSS
    with gr.Blocks(**kw) as demo:
        gr.HTML(f"<style>{CSS}</style><script>document.documentElement.classList.add('dark');document.body.classList.add('dark');</script>")
        with gr.Row(elem_id="hdr"):
            gr.Markdown("# ⚡ Studio 05 — Automation, Batch Scale & Multi-Channel Growth Hub (Pro v6)\n**1-Click AI Influencer & Story Autopilot + Studio 00 Batch Calendar Loader + 1080p CRF-18 Export (T4 & Disk Safe)**")
            with gr.Column(scale=0, min_width=320):
                vram_btn = gr.Button("🧹 Clear VRAM & Temp Cache", variant="secondary")
                gpu_box = gr.Textbox(value=gpu_status(), show_label=False, interactive=False)
        banner = gr.Textbox(value=drive_status(), show_label=False, interactive=False)
        vram_btn.click(clear_vram_and_disk, None, gpu_box)

        with gr.Accordion("☁️ Google Drive Sync (Colab + Kaggle Both) & Shared Master Hub", open=False):
            with gr.Row():
                colab_btn = gr.Button("⚡ 1-Click Connect (For Google Colab Users)", variant="secondary")
                colab_msg = gr.Textbox(label="Colab Drive Note", interactive=False, scale=2)
            gr.Markdown("**Kaggle / Manual OAuth Connect (Upload `client_secrets.json`):**")
            with gr.Row():
                secrets = gr.File(label="client_secrets.json (auto-detected if attached)", file_types=[".json"], height=85)
                with gr.Column():
                    s1 = gr.Button("Step 1: Generate Google Sign-In Link", variant="primary")
                    link = gr.Markdown()
            with gr.Row():
                code = gr.Textbox(label="Step 2: Paste Verification URL or Code", placeholder="http://localhost/?code=4/0A... ya sirf code paste karein", scale=2)
                s2 = gr.Button("Connect & Sync Drive Hub", variant="primary", scale=1)
            dmsg = gr.Textbox(label="Drive status", interactive=False)
            s1.click(drive_step1, secrets, link)

            with gr.Row():
                hf_tok_box = gr.Textbox(label="Optional HF Token (Not needed if cached in Drive)", type="password")
                hf_tok_btn = gr.Button("🔐 Apply HF Token", variant="secondary")
                ref_hub_btn = gr.Button("♻️ Refresh Hub Assets", variant="primary")
            hub_msg = gr.Textbox(label="Hub Status", interactive=False)
            hf_tok_btn.click(set_hf_token, hf_tok_box, hub_msg)

        with gr.Tabs():
            # ---------------- 1. 1-CLICK IDEA-TO-VIDEO AUTOPILOT ----------------
            with gr.Tab("⚡ 1. 1-Click Idea-to-Video Autopilot"):
                gr.Markdown("💡 **Sabse Aasan Autopilot:** Neeche **1-Click Character / Channel Preset** chunein (ya apna idea likhein) → **Run Autopilot** dabayein—Script + Voice + Visuals + 1080p MP4 ek click me taiyar!")
                with gr.Row():
                    ap_char_preset = gr.Dropdown(
                        list(AUTOPILOT_PRESETS.keys()),
                        value="💃 AI Influencer: Alina Kapoor (Fashion & Lifestyle Reel)",
                        label="⚡ 1-Click Character / Channel Preset (Auto-Sets Idea, Style, Ratio & Voice)",
                        scale=2,
                    )
                    ap_preset = gr.Dropdown(["UGC / Creator Reel (Candid & Viral)", "Documentary / Storytelling Video", "AI Influencer Talking Reel"], value="AI Influencer Talking Reel", label="Autopilot Style", scale=1)
                ap_idea = gr.Textbox(
                    label="💡 Video Idea / Topic (Auto-filled by Preset — aap edit bhi kar sakte hain)",
                    value=AUTOPILOT_PRESETS["💃 AI Influencer: Alina Kapoor (Fashion & Lifestyle Reel)"][0],
                    lines=2,
                )
                with gr.Row():
                    ap_aspect = gr.Dropdown(["9:16 Vertical (1080x1920)", "16:9 Horizontal (1920x1080)"], value="9:16 Vertical (1080x1920)", label="Format")
                    ap_model = gr.Dropdown(IMAGE_MODELS, value=IMAGE_MODELS[0], label="Visual Engine")
                    ap_voice = gr.Dropdown(["hi-IN-SwaraNeural", "hi-IN-AnanyaNeural", "hi-IN-MadhurNeural", "en-IN-NeerjaNeural", "en-IN-PrabhatNeural"], value="hi-IN-SwaraNeural", label="Voice")
                    ap_subs = gr.Checkbox(value=True, label="Burn Auto Captions")
                with gr.Accordion("⚙️ Autopilot Advanced Settings (Scene Count, Face Lock & BGM)", open=False):
                    with gr.Row():
                        ap_scenes = gr.Slider(3, 8, value=4, step=1, label="Number of Scenes")
                        ap_face_up = gr.Image(label="Optional Face Lock Image", type="filepath")
                        ap_face_saved = gr.Dropdown(choices=list_hub_files("faces"), value="None", label="Or Pick Saved Face")
                        ap_face_str = gr.Slider(0.20, 1.00, value=0.68, step=0.04, label="Face Lock Strength")
                    with gr.Row():
                        ap_bgm_saved = gr.Dropdown(choices=list_hub_files("music"), value="None", label="Saved BGM")
                        ap_bgm_up = gr.Audio(label="Or Upload BGM", type="filepath")
                        ap_bgm_vol = gr.Slider(0.05, 0.50, value=0.18, step=0.05, label="BGM Volume")

                ap_char_preset.change(apply_autopilot_preset, [ap_char_preset], [ap_idea, ap_preset, ap_aspect, ap_voice])
                ap_btn = gr.Button("🚀 Run 1-Click 1080p Idea-to-Video Autopilot", variant="primary")
                ap_script_out = gr.Textbox(label="Auto-Generated Humanized Script", lines=4)
                with gr.Row():
                    ap_vid_out = gr.Video(label="Final Autopilot Video (1080p MP4)")
                    ap_gal_out = gr.Gallery(label="Generated Scene Frames", columns=3)
                ap_msg = gr.Textbox(label="Autopilot Status", interactive=False)

            # ---------------- 2. BULK REELS & SERIES FACTORY ----------------
            with gr.Tab("🏭 2. Bulk Reels Factory (Disk-Safe)"):
                gr.Markdown("💡 **Batch Video Queue:** Har line par 1 video idea likhein (ya Studio 00 ka Content Calendar CSV load karein) → saari 1080p Reels ek-ek karke auto-cleanup ke saath banengi.")
                with gr.Accordion("📥 Direct Import from Studio 00 Calendar (.CSV)", open=False):
                    with gr.Row():
                        bk_cal_dd = gr.Dropdown(choices=list_hub_files("captions"), value="None", label="Pick Studio 00 Schedule CSV (06_captions_hashtags)")
                        bk_load_cal_btn = gr.Button("📥 Load Topics into Queue", variant="secondary")
                        bk_script_dd = gr.Dropdown(choices=list_hub_files("scripts"), value="None", label="Saved Scripts Reference")
                bk_ideas = gr.Textbox(label="Batch Ideas List (1 Video Idea per line — up to 12 videos)", lines=6, placeholder="Idea 1: Subah jaldi uthne ka asli science...\nIdea 2: Indore ke best street food spots...\nIdea 3: AI tools jo aapka 5 ghante ka kaam 10 minute mein karein...")
                with gr.Row():
                    bk_preset = gr.Dropdown(["UGC / Creator Reel (Candid & Viral)", "Documentary / Storytelling Video", "AI Influencer Talking Reel"], value="UGC / Creator Reel (Candid & Viral)", label="Batch Style")
                    bk_model = gr.Dropdown(IMAGE_MODELS, value=IMAGE_MODELS[0], label="Visual Engine")
                    bk_voice = gr.Dropdown(["hi-IN-SwaraNeural", "hi-IN-MadhurNeural", "en-IN-NeerjaNeural", "en-IN-PrabhatNeural"], value="hi-IN-SwaraNeural", label="Voice")
                    bk_subs = gr.Checkbox(value=True, label="Burn Captions")
                with gr.Accordion("⚙️ Batch Fine-Tune & Disk Cleanup Settings", open=False):
                    with gr.Row():
                        bk_scenes = gr.Slider(3, 6, value=3, step=1, label="Scenes per Reel")
                        bk_bgm_saved = gr.Dropdown(choices=list_hub_files("music"), value="None", label="Saved BGM")
                        bk_bgm_up = gr.Audio(label="Or Upload BGM", type="filepath")
                        bk_bgm_vol = gr.Slider(0.05, 0.50, value=0.18, step=0.05, label="BGM Volume")
                        bk_clean = gr.Checkbox(value=True, label="Auto Clean Temp Files & VRAM After Each Video")
                bk_btn = gr.Button("🏭 Start Batch Render Queue (1080p MP4)", variant="primary")
                bk_gal_out = gr.Gallery(label="Batch Rendered Reels (Click any video to preview/download)", columns=3)
                bk_msg = gr.Textbox(label="Batch Queue Log", interactive=False, lines=6)

            # ---------------- 3. MULTI-STATE & REGIONAL PROMO GENERATOR ----------------
            with gr.Tab("🌍 3. Regional & Multi-State Promo Pack"):
                gr.Markdown("### 1-Click State-Wise Promotional Posters, Auto-Wrapped Brand Overlay & Localized Captions")
                with gr.Row():
                    rg_brand = gr.Textbox(label="Brand / Page Name", value="Apna Connection")
                    rg_offer = gr.Textbox(label="Headline / Offer / Tagline (Auto-wraps cleanly)", placeholder="e.g. Apne hi state mein bharosemand rishta aur parivar ka saath...")
                    rg_logo = gr.Image(label="Optional Brand Logo (PNG)", type="filepath")
                rg_scene = gr.Textbox(label="Visual Scene Description", lines=2, placeholder="e.g. Warm smiling Indian family and young couple in traditional festive attire, welcoming natural daylight...")
                rg_states = gr.CheckboxGroup(choices=INDIAN_STATES_DEFAULT, value=["Madhya Pradesh", "Uttar Pradesh", "Rajasthan", "Gujarat", "Punjab"], label="Select Target States")
                with gr.Row():
                    rg_aspect = gr.Dropdown(list(ASPECT_RATIOS), value="4:5 Portrait (Instagram Feed — 896x1152)", label="Poster Format")
                    rg_model = gr.Dropdown(IMAGE_MODELS, value=IMAGE_MODELS[0], label="Visual Engine")
                    rg_overlay = gr.Checkbox(value=True, label="Add Brand & State Banner Overlay")
                rg_btn = gr.Button("🌍 Generate Multi-State Posters & Captions", variant="primary")
                rg_gal_out = gr.Gallery(label="Generated State Posters", columns=4)
                with gr.Row():
                    rg_caps_out = gr.Textbox(label="Ready-to-Post Regional Captions & Hashtags", lines=8)
                    rg_txt_file = gr.File(label="Download Captions .TXT")
                rg_msg = gr.Textbox(label="Regional Pack Status", interactive=False)

            # ---------------- 4. MULTI-CHANNEL GROWTH & SEO PACKAGER ----------------
            with gr.Tab("📦 4. Multi-Channel Growth Packager"):
                gr.Markdown("### Turn 1 Topic or Script into Complete Packs for Instagram, YouTube Shorts, YouTube Long & Facebook")
                mc_topic = gr.Textbox(label="Master Topic or Paste Full Script", lines=6)
                with gr.Row():
                    mc_lang = gr.Dropdown(["Conversational Hinglish", "Hindi", "Indian English"], value="Conversational Hinglish", label="Target Language")
                    mc_cta = gr.Textbox(label="Custom Call-To-Action (CTA)", value="Comment mein apni rai zaroor likhein aur follow/subscribe karein!")
                mc_btn = gr.Button("📦 Generate All-Platform Growth Pack", variant="primary")
                mc_out = gr.Textbox(label="Multi-Channel Hooks, Titles, Descriptions & Hashtags", lines=14)
                mc_file = gr.File(label="Download Growth Pack .TXT")
                mc_msg = gr.Textbox(label="Packager Status", interactive=False)

            # ---------------- 5. MASTER HUB & CONTENT CALENDAR ----------------
            with gr.Tab("🗂️ 5. Master Hub & Content Calendar"):
                gr.Markdown("### Monitor Your Disk, Inspect All Studio Assets, Generate Posting Calendar & Backup ZIP")
                with gr.Row():
                    hub_scan_btn = gr.Button("🔍 Inspect All Hub Folders & Disk", variant="secondary")
                    hub_zip_btn = gr.Button("📦 Export Clean Master Hub Backup ZIP", variant="primary")
                hub_overview_box = gr.Textbox(label="AI_Studio_Master_Hub Status", lines=10, interactive=False)
                hub_zip_file = gr.File(label="Download Hub Backup ZIP")

                gr.Markdown("### 📅 Auto Content Calendar Generator (.CSV)")
                with gr.Row():
                    cal_niche = gr.Textbox(label="Channel / Brand Niche", placeholder="e.g. AI Influencer & Tech Tips, ya Regional Brand Marketing...")
                    cal_days = gr.Slider(7, 30, value=14, step=7, label="Plan Duration (Days)")
                    cal_start = gr.Textbox(label="Start Date (YYYY-MM-DD)", value=datetime.date.today().isoformat())
                cal_btn = gr.Button("📅 Generate Content Calendar (.CSV)", variant="primary")
                cal_preview = gr.Textbox(label="Schedule Preview", lines=8, interactive=False)
                cal_csv_file = gr.File(label="Download Calendar .CSV")
                cal_msg = gr.Textbox(label="Calendar Status", interactive=False)

        # Wire all callbacks cleanly
        colab_btn.click(drive_connect_colab_native, [], [colab_msg, banner, ap_face_saved, bk_script_dd, bk_cal_dd, ap_bgm_saved, bk_bgm_saved])
        s2.click(drive_step2, code, [dmsg, banner, ap_face_saved, bk_script_dd, bk_cal_dd, ap_bgm_saved, bk_bgm_saved])
        ref_hub_btn.click(refresh_all_hub_assets, None, [hub_msg, ap_face_saved, bk_script_dd, bk_cal_dd, ap_bgm_saved, bk_bgm_saved])

        # 1. Autopilot
        ap_btn.click(run_one_click_autopilot, [ap_idea, ap_preset, ap_aspect, ap_scenes, ap_model, ap_voice, ap_face_up, ap_face_saved, ap_face_str, ap_bgm_saved, ap_bgm_up, ap_bgm_vol, ap_subs], [ap_script_out, ap_vid_out, ap_gal_out, ap_msg])

        # 2. Bulk Factory
        bk_load_cal_btn.click(load_studio00_calendar_to_batch, bk_cal_dd, [bk_ideas, bk_msg])
        bk_btn.click(run_bulk_reels_factory, [bk_ideas, bk_preset, bk_scenes, bk_model, bk_voice, bk_bgm_saved, bk_bgm_up, bk_bgm_vol, bk_subs, bk_clean], [bk_gal_out, bk_msg])

        # 3. Regional Pack
        rg_btn.click(generate_regional_promo_pack, [rg_brand, rg_offer, rg_scene, rg_states, rg_logo, rg_aspect, rg_model, rg_overlay], [rg_gal_out, rg_caps_out, rg_txt_file, rg_msg])

        # 4. Multi-Channel Growth
        mc_btn.click(build_multichannel_seo_pack, [mc_topic, mc_lang, mc_cta], [mc_out, mc_file, mc_msg])

        # 5. Master Hub & Calendar
        hub_scan_btn.click(inspect_master_hub, None, hub_overview_box)
        hub_zip_btn.click(export_hub_backup_zip, None, [hub_zip_file, hub_overview_box])
        cal_btn.click(generate_content_calendar_csv, [cal_niche, cal_days, cal_start], [cal_preview, cal_csv_file, cal_msg])

    return demo

# ------------------------------------------------------------------ Smart Single-Fallback Tunnel (Same as Studio 00–04)
_ACTIVE_TUNNELS = []

def _show_new_tab_banner(url, label="Live Link"):
    print(f"\n====================================================", flush=True)
    print(f"🚀 STUDIO 05 LINK ({label}): {url}", flush=True)
    print(f"====================================================\n", flush=True)
    try:
        from IPython.display import display, HTML
        display(HTML(
            f'<div style="margin:12px 0;padding:16px;background:#111622;border:2px solid #f59e0b;border-radius:12px;font-family:sans-serif;">'
            f'<div style="color:#fbbf24;font-size:15px;font-weight:700;margin-bottom:6px;">🚀 AI Studio 05 Ready ({label}):</div>'
            f'<a href="{url}" target="_blank" rel="noopener" style="display:inline-block;padding:10px 18px;background:#f59e0b;color:#000000;font-weight:800;font-size:16px;border-radius:8px;text-decoration:none;">👉 Click Here to Open Studio 05</a>'
            f'<div style="margin-top:8px;color:#38bdf8;font-size:13px;word-break:break-all;">{url}</div>'
            f'</div>'
        ))
    except Exception:
        pass

def _read_proc_for_url(proc, pattern, timeout_sec=22):
    deadline = time.time() + timeout_sec
    buf = ""
    while time.time() < deadline:
        if proc.poll() is not None:
            break
        rlist, _, _ = select.select([proc.stdout], [], [], 0.3)
        if rlist:
            chunk = os.read(proc.stdout.fileno(), 4096).decode("utf-8", errors="ignore")
            if chunk:
                buf += chunk
                m = re.search(pattern, buf)
                if m:
                    return m.group(0)
    return None

def _start_single_fallback_tunnel(port=7860):
    # Priority 1: Cloudflare (sirf tab chalega jab Gradio share fail ho)
    try:
        cf_bin = shutil.which("cloudflared")
        if not cf_bin:
            cf_path = "/kaggle/working/cloudflared" if IS_KAGGLE else os.path.abspath("cloudflared")
            if not os.path.exists(cf_path) or os.path.getsize(cf_path) < 1000000:
                subprocess.run(["curl", "-sL", "-o", cf_path, "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"], timeout=60, check=False)
            if os.path.exists(cf_path) and os.path.getsize(cf_path) > 1000000:
                os.chmod(cf_path, 0o755)
                cf_bin = cf_path
        if cf_bin:
            proc = subprocess.Popen([cf_bin, "tunnel", "--protocol", "http2", "--edge-ip-version", "4", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            url = _read_proc_for_url(proc, r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", timeout_sec=25)
            if url:
                _ACTIVE_TUNNELS.append(proc)
                _show_new_tab_banner(url, "Cloudflare Backup")
                return url
            proc.terminate()
    except Exception:
        pass

    # Priority 2: Pinggy (sirf tab chalega jab Gradio aur Cloudflare dono fail hon)
    try:
        proc = subprocess.Popen(["ssh", "-p", "443", "-o", "StrictHostKeyChecking=no", "-o", "ServerAliveInterval=30", "-R", f"0:127.0.0.1:{port}", "a.pinggy.io"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        url = _read_proc_for_url(proc, r"https://[a-zA-Z0-9-]+\.a\.free\.pinggy\.link", timeout_sec=20)
        if url:
            _ACTIVE_TUNNELS.append(proc)
            _show_new_tab_banner(url, "Pinggy Backup")
            return url
        proc.terminate()
    except Exception:
        pass
    return None

def launch_studio05(share=True, debug=False, port=7860):
    import inspect
    demo = build_ui()
    launch_params = inspect.signature(demo.launch).parameters
    extra_kw = {}
    if "theme" in launch_params:
        extra_kw["theme"] = _studio_theme()
    if "css" in launch_params:
        extra_kw["css"] = CSS
    res = None
    try:
        res = demo.launch(share=share, debug=debug, server_name="0.0.0.0", server_port=port, prevent_thread_lock=True, **extra_kw)
    except Exception:
        res = demo.launch(share=False, debug=debug, server_name="0.0.0.0", server_port=port, prevent_thread_lock=True, **extra_kw)

    share_url = getattr(demo, "share_url", None) or (res[2] if isinstance(res, tuple) and len(res) >= 3 else None)
    if share_url and str(share_url).startswith("http"):
        _show_new_tab_banner(share_url, "Gradio Live")
    else:
        _start_single_fallback_tunnel(port=port)
    return res

if __name__ == "__main__":
    launch_studio05(share=True, debug=False, port=7860)
