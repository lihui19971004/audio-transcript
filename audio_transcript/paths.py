"""Central project paths.

Keep filesystem layout decisions here so moving a model, data or web asset only
requires changing one place.
"""

from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent

AUDIO_DIR = PROJECT_ROOT / "audio"
MODELS_DIR = PROJECT_ROOT / "models"
WEB_DIR = PACKAGE_DIR / "web"
ENV_FILE = PROJECT_ROOT / ".env"
CUSTOM_TEMPLATES_FILE = PROJECT_ROOT / "templates.json"

SENSEVOICE_DIR = MODELS_DIR / "sensevoice"
PARAFORMER_ONNX_DIR = MODELS_DIR / "paraformer-onnx"
PARAFORMER_PYTORCH_DIR = MODELS_DIR / "paraformer-pytorch"
SILERO_VAD = MODELS_DIR / "silero_vad.onnx"

WHISPER_SMALL_DIR = MODELS_DIR / "whisper-small"
WHISPER_TURBO_DIR = MODELS_DIR / "whisper-large-v3-turbo"
WHISPER_LARGE_DIR = MODELS_DIR / "whisper-large-v3"
