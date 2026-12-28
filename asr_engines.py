import glob
import hashlib
import io
import os
import re
import time

import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio
from huggingface_hub import snapshot_download

HF_REPO_ID = os.getenv("SUARAKASIR_HF_REPO", "wisnont/suarakasir-models")
LOCAL_MODEL_DIR = os.path.join("models", "m3_whisper_ct2")
LOCAL_CATALOG_PATH = "catalog_10sku.json"


def normalize_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def dedup_adjacent_words(text: str) -> str:
    return re.sub(r"\b([a-z0-9']+)(?:\s+\1)+\b", r"\1", text)


def trim_edges_only(wav: np.ndarray, sr: int = 16000, top_db: float = 30.0) -> np.ndarray:
    """Potong hening awal dan akhir dengan NumPy murni."""
    if wav is None or len(wav) == 0:
        return wav
    frame_len, hop = 1024, 256
    if len(wav) < frame_len:
        return wav
    n_frames = 1 + (len(wav) - frame_len) // hop
    idx = np.arange(frame_len)[None, :] + np.arange(n_frames)[:, None] * hop
    rms = np.sqrt(np.mean(wav[idx] ** 2, axis=1) + 1e-12)
    ref = float(np.max(rms))
    if ref <= 1e-6:
        return wav
    thresh = ref * (10.0 ** (-top_db / 20.0))
    non_silent = np.where(rms > thresh)[0]
    if len(non_silent) == 0:
        return wav
    s = int(non_silent[0] * hop)
    e = int(min(len(wav), non_silent[-1] * hop + frame_len))
    pad = int(0.15 * sr)
    return wav[max(0, s - pad):min(len(wav), e + pad)]


def load_audio_16k_from_bytes(audio_bytes: bytes) -> np.ndarray:
    """Decode WAV/WebM/MP3/M4A dari browser menjadi float32 mono 16 kHz."""
    try:
        return decode_audio(io.BytesIO(audio_bytes), sampling_rate=16000).astype(np.float32)
    except Exception:
        wav, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != 16000:
            new_len = max(1, int(round(len(wav) * 16000 / sr)))
            wav = np.interp(
                np.linspace(0, len(wav) - 1, new_len),
                np.arange(len(wav)),
                wav,
            )
        return wav.astype(np.float32)


def _file_sha256_short(path: str, length: int = 12) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:length]


def resolve_production_assets():
    model_dir = LOCAL_MODEL_DIR if os.path.exists(os.path.join(LOCAL_MODEL_DIR, "model.bin")) else None
    catalog_path = LOCAL_CATALOG_PATH if os.path.exists(LOCAL_CATALOG_PATH) else None
    source_label = "Lokal"

    if model_dir is None or catalog_path is None:
        source_label = f"HF Hub ({HF_REPO_ID})"
        cache_dir = snapshot_download(
            repo_id=HF_REPO_ID,
            allow_patterns=["*m3_whisper*", "*catalog*.json"],
        )
        if model_dir is None:
            bins = sorted(glob.glob(os.path.join(cache_dir, "**", "model.bin"), recursive=True))
            m3_v1_bins = [b for b in bins if "v2" not in b.lower() and "lora" not in b.lower()]
            chosen = m3_v1_bins[0] if m3_v1_bins else (bins[0] if bins else None)
            if not chosen:
                raise FileNotFoundError(
                    f"Model M3 (model.bin) tidak ditemukan di lokal maupun repo '{HF_REPO_ID}'."
                )
            model_dir = os.path.dirname(chosen)

        if catalog_path is None:
            cats = glob.glob(os.path.join(cache_dir, "**", "*catalog*.json"), recursive=True)
            if not cats:
                raise FileNotFoundError(
                    f"File catalog_10sku.json tidak ditemukan di lokal maupun repo '{HF_REPO_ID}'."
                )
            catalog_path = cats[0]

    return model_dir, catalog_path, source_label


class ProductionASR:
    """Engine ASR produksi terkunci pada M3-v1 (Whisper-small Full FT CT2 int8)."""

    def __init__(self, model_dir: str, source_label: str = "Lokal"):
        self.model_dir = model_dir
        model_bin = os.path.join(model_dir, "model.bin")
        size_mb = round(os.path.getsize(model_bin) / (1024 * 1024), 2) if os.path.exists(model_bin) else 0.0
        sha_short = _file_sha256_short(model_bin) if os.path.exists(model_bin) else "unknown"

        self.model_info = {
            "source": source_label,
            "folder_name": os.path.basename(os.path.normpath(model_dir)),
            "full_path": model_dir,
            "model_bin_mb": size_mb,
            "sha256_short": sha_short,
            "compute_type": "int8 (CPU)",
        }
        print(f"[SUARAKASIR] Loaded ASR Model: {self.model_info}", flush=True)

        self.model = WhisperModel(
            model_dir,
            device="cpu",
            compute_type="int8",
            cpu_threads=min(2, os.cpu_count() or 2),
        )

    def transcribe_bytes(self, audio_bytes: bytes):
        wav_raw = load_audio_16k_from_bytes(audio_bytes)
        dur_sec = max(len(wav_raw) / 16000.0, 0.01)
        wav = trim_edges_only(wav_raw, sr=16000)

        t0 = time.perf_counter()
        segs, _ = self.model.transcribe(
            wav,
            language="id",
            beam_size=5,
            vad_filter=False,
            condition_on_previous_text=False,
            repetition_penalty=1.15,
            compression_ratio_threshold=2.0,
        )
        raw_text = " ".join(s.text for s in segs)
        transcript = dedup_adjacent_words(normalize_text(raw_text))
        elapsed = time.perf_counter() - t0
        return transcript, elapsed, dur_sec
