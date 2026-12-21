"""Download and verify the ModelScope Paraformer v2.0.4 inference files."""

import hashlib
from pathlib import Path
import sys
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audio_transcript.paths import PARAFORMER_PYTORCH_DIR

MODEL = "speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
URL = f"https://modelscope.cn/api/v1/models/iic/{MODEL}/repo"
TARGET = PARAFORMER_PYTORCH_DIR
FILES = {
    "tokens.json": (93676, "2b20c2b12572d682afff84ce1c8d560f67b8b32a4c1f21567411d141ed352127"),
    "config.yaml": (2509, "bfd424b9f61846aac63591e96fe24d66b35f4643bddcb4b9bb759db8f987ab79"),
    "configuration.json": (472, "b7d2917954fc547e43ad61486a5248596738cf5909907eade11e71c56f446f34"),
    "am.mvn": (11203, "29b3c740a2c0cfc6b308126d31d7f265fa2be74f3bb095cd2f143ea970896ae5"),
    "seg_dict": (8287834, "59a2ef803a3f1648ad03a2e1480db1c1ee0c0d7dc4ef4dbd16cea33944329022"),
    "model.pt": (880502012, "5bba782a5e9196166233b9ab12ba04cadff9ef9212b4ff6153ed9290ff679025"),
}


def verify(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() == digest


def download(name, size, digest):
    target = TARGET / name
    if target.exists():
        if not verify(target, size, digest):
            raise ValueError(f"Existing {name} fails verification")
        print(f"Verified {name}", flush=True)
        return
    partial = target.with_suffix(target.suffix + ".part")
    url = URL + "?" + urlencode({"Revision": "v2.0.4", "FilePath": name})
    for attempt in range(5):
        offset = partial.stat().st_size if partial.exists() else 0
        try:
            if offset >= size and not verify(partial, size, digest):
                raise ValueError(f"Checksum mismatch for {partial.name}")
            if offset < size:
                request = Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
                with urlopen(request, timeout=25) as response:
                    if response.status == 206:
                        if not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                            raise OSError("Unexpected download range")
                    elif response.status == 200:
                        offset = 0
                    last_update = time.monotonic()
                    with partial.open("ab" if offset else "wb") as file:
                        while block := response.read(1024 * 1024):
                            file.write(block)
                            offset += len(block)
                            if offset > size:
                                raise ValueError(f"Unexpected size for {name}")
                            if time.monotonic() - last_update >= 10:
                                print(f"{name}: {offset / 1e6:.1f} / {size / 1e6:.1f} MB", flush=True)
                                last_update = time.monotonic()
            if partial.stat().st_size < size:
                raise OSError("Incomplete download")
            if not verify(partial, size, digest):
                raise ValueError(f"Checksum mismatch for {partial.name}")
            partial.rename(target)
            print(f"Verified {name}", flush=True)
            return
        except OSError as error:
            if attempt == 4:
                raise
            print(f"Retrying {name}: {error}", flush=True)
            time.sleep(1)


if __name__ == "__main__":
    TARGET.mkdir(exist_ok=True)
    for filename, spec in FILES.items():
        download(filename, *spec)
