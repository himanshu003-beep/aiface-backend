"""Verified setup helper to download MiniFASNetV2 ONNX weights (Apache-2.0)."""

import hashlib
import urllib.request
from pathlib import Path

MODEL_URL = (
    "https://github.com/yakhyo/face-anti-spoofing/releases/download/weights/MiniFASNetV2.onnx"
)
EXPECTED_SHA256 = "b32929adc2d9c34b9486f8c4c7bc97c1b69bc0ea9befefc380e4faae4e463907"
TARGET_PATH = Path(__file__).resolve().parent / "models" / "minifasnetv2.onnx"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_model() -> Path:
    TARGET_PATH.parent.mkdir(parents=True, exist_ok=True)
    if TARGET_PATH.is_file() and sha256_file(TARGET_PATH) == EXPECTED_SHA256:
        print(f"[OK] Verified MiniFASNetV2 ONNX already present at {TARGET_PATH}")
        return TARGET_PATH

    print(f"[*] Downloading Apache-2.0 MiniFASNetV2 ONNX -> {TARGET_PATH}")
    urllib.request.urlretrieve(MODEL_URL, TARGET_PATH)
    digest = sha256_file(TARGET_PATH)
    if digest != EXPECTED_SHA256:
        TARGET_PATH.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA256 mismatch for {TARGET_PATH}: expected {EXPECTED_SHA256}, got {digest}"
        )
    print(f"[+] Download verified ({TARGET_PATH.stat().st_size} bytes, sha256={digest})")
    return TARGET_PATH


if __name__ == "__main__":
    ensure_model()
