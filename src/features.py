""""Wspolna logika cech audio. 

Pipeline: wczytanie -> resampling do 16 kHz -> okno 3s -> log-mel (stale odniesienie dB)
-> skalowanie do [0, 1] stalym zakresem [db_min, db_max] -> (opcjonalnie) uint8.

poprzednia wersja uzywala ref=np.max liczonego osobno dla kazdego klipu, przez co
cisza/szum wygladaly jak glosny sygnal, a na urzadzeniu wymagaloby to calych 3 s nagrania
przed normalizacja. Teraz skala jest stala i taka sama dla kazdej probki.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import librosa
import numpy as np

SAMPLE_RATE = 16000
DURATION = 3
N_SAMPLES = SAMPLE_RATE * DURATION  # 48000

N_FFT = 512
HOP_LENGTH = 160  # 10 ms
N_MELS = 64
FMIN = 0
FMAX = SAMPLE_RATE // 2
N_FRAMES = 1 + N_SAMPLES // HOP_LENGTH  # 301 (center=True)
INPUT_SHAPE = (N_MELS, N_FRAMES)  # (64, 301)


@dataclass
class NormConfig:
    """staly zakres dB uzyty do skalowania log-mel do [0, 1] (zapisywany do pliku)"""

    db_min: float
    db_max: float

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path) -> "NormConfig":
        return cls(**json.loads(Path(path).read_text()))


def load_audio(path) -> np.ndarray:
    """wczytuje WAV, zamienia na mono 16 kHz i ujednolica dlugisc do 3s"""
    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    return librosa.util.fix_length(audio, size=N_SAMPLES)


def log_mel_db(audio: np.ndarray) -> np.ndarray:
    """Log-mel w dB wzgledem stalego odniesienia (ref=1.0), bez przycinania wzgledem maksimum"""
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
        power=2.0,
        center=True,
    )
    return librosa.power_to_db(mel, ref=1.0, top_db=None).astype(np.float32)


def normalize(log_mel: np.ndarray, cfg: NormConfig) -> np.ndarray:
    scaled = (log_mel - cfg.db_min) / (cfg.db_max - cfg.db_min)
    return np.clip(scaled, 0.0, 1.0).astype(np.float32)


def preprocess_audio(path, cfg: NormConfig) -> np.ndarray:
    """plik WAV -> znormalizowany log-mel float32 o ksztalcie (64, 301), wartosci w [0, 1]"""
    return normalize(log_mel_db(load_audio(path)), cfg)


def to_uint8(x: np.ndarray) -> np.ndarray:
    """[0, 1] -> 0..255 (4x mniej miejsca)"""
    return np.round(np.clip(x, 0.0, 1.0) * 255.0).astype(np.uint8)


def from_uint8(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float32) / 255.0


def estimate_norm_config(paths, lo_pct: float = 1.0, hi_pct: float = 99.9, seed: int = 42,
                         max_values: int = 20_000_000) -> NormConfig:
    """wyznacza staly zakres dB z percentyli na probce klipow"""
    rng = np.random.default_rng(seed)
    chunks = [log_mel_db(load_audio(p)).ravel() for p in paths]
    values = np.concatenate(chunks)
    if len(values) > max_values:
        values = rng.choice(values, size=max_values, replace=False)
    lo, hi = np.percentile(values, [lo_pct, hi_pct])
    return NormConfig(db_min=float(round(lo, 1)), db_max=float(round(hi, 1)))


def high_band_fraction(path, cutoff_hz: float = 8000.0, n_fft: int = 1024) -> float:
    """Jaka czesc energii klipu (w oryginalnej czestotliwosci probkowania) lezy powyzej cutoff_hz.

    sluzy do sprawdzenia, ile informacji tracimy przy resamplingu do 16 kHz (pasmo do 8 kHz).
    """
    audio, sr = librosa.load(path, sr=None, mono=True)
    power = np.abs(librosa.stft(audio, n_fft=n_fft)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    total = power.sum()
    if total <= 0:
        return 0.0
    return float(power[freqs >= cutoff_hz].sum() / total)