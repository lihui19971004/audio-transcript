import hashlib
import io
from unittest.mock import patch
from dataclasses import replace
import tempfile
import unittest
from pathlib import Path

from audio_transcript.models import CATALOG, ModelFile, download_file, is_ready, verify_file


class ModelCatalogTests(unittest.TestCase):
    def test_catalog_contains_expected_models(self):
        for model_id in ("sensevoice", "paraformer", "paraformer-pytorch", "silero-vad"):
            self.assertIn(model_id, CATALOG)

    def test_sensevoice_ready(self):
        with patch("audio_transcript.models.verify_file", return_value=True) as check:
            self.assertTrue(is_ready("sensevoice"))
            self.assertEqual(check.call_count, len(CATALOG["sensevoice"].files))

    def test_missing_model_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            spec = replace(CATALOG["paraformer"], directory=Path(temp))
            with patch.dict(CATALOG, {"paraformer": spec}):
                self.assertFalse(is_ready("paraformer"))

    def test_resume_and_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec = replace(CATALOG["paraformer"], directory=Path(tmp))
            target = spec.directory / "model.bin"
            partial = spec.directory / "model.bin.part"
            partial.write_bytes(b"abc")
            mf = ModelFile("model.bin", "https://example.invalid/test", 6,
                           hashlib.sha256(b"abcdef").hexdigest())
            response = io.BytesIO(b"def")
            response.status = 206
            response.headers = {"Content-Range": "bytes 3-5/6"}
            with patch("audio_transcript.models.urlopen", return_value=response) as request:
                download_file(spec, mf, lambda *args, **kwargs: None)
                self.assertEqual(request.call_args.args[0].get_header("Range"), "bytes=3-")
            self.assertEqual(target.read_bytes(), b"abcdef")
            self.assertFalse(partial.exists())

    def test_invalid_download_does_not_replace_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec = replace(CATALOG["paraformer"], directory=Path(tmp))
            target = spec.directory / "model.bin"
            target.write_bytes(b"old")
            mf = ModelFile("model.bin", "https://example.invalid/test", 6, "0" * 64)
            response = io.BytesIO(b"badbad")
            response.status = 200
            with patch("audio_transcript.models.urlopen", return_value=response):
                with self.assertRaises(ValueError):
                    download_file(spec, mf, lambda *args, **kwargs: None)
            self.assertEqual(target.read_bytes(), b"old")

    def test_unknown_model_not_ready(self):
        self.assertFalse(is_ready("nope"))

    def test_verify_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.bin"
            data = b"hello"
            path.write_bytes(data)
            digest = hashlib.sha256(data).hexdigest()
            self.assertTrue(verify_file(path, len(data), digest))
            self.assertFalse(verify_file(path, len(data), "0" * 64))
            self.assertFalse(verify_file(path, len(data) + 1, digest))
            self.assertTrue(verify_file(path, None, None))
            self.assertFalse(verify_file(Path(directory) / "missing.bin", None, None))


if __name__ == "__main__":
    unittest.main()
