import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from audio_transcript.engines.openai_compat import OpenAICompatEngine


def _engine(settings=None, progress=lambda *a, **k: None):
    return OpenAICompatEngine(language="auto", progress=progress, settings=settings)


class OpenAICompatTests(unittest.TestCase):
    def test_parse_verbose_segments(self):
        engine = _engine()
        result = {"segments": [
            {"start": 0.0, "end": 2.5, "text": "你好"},
            {"start": 2.5, "end": 5.0, "text": "世界"},
        ]}
        segments = engine._parse(result, Path("x.mp3"))
        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[0][0], "00:00:00.000")
        self.assertEqual(segments[0][1], "00:00:02.500")
        self.assertEqual(segments[0][2], "你好")

    def test_parse_plain_text_fallback(self):
        engine = _engine()
        engine._duration = lambda audio: 5.0
        segments = engine._parse({"text": "你好世界"}, Path("x.mp3"))
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0][0], "00:00:00.000")
        self.assertEqual(segments[0][1], "00:00:05.000")
        self.assertEqual(segments[0][2], "你好世界")

    def test_parse_empty(self):
        self.assertEqual(_engine()._parse({}, Path("x.mp3")), [])

    def test_multipart_contains_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "a.mp3"
            audio.write_bytes(b"FAKEAUDIO")
            engine = _engine(settings={"base_url": "http://x", "api_key": "k", "model": "m"})
            body = engine._multipart("BOUNDARY", audio, verbose=True)
        for token in (b"BOUNDARY", b'name="file"', b'name="model"', b"response_format",
                      b"timestamp_granularities[]", b"FAKEAUDIO"):
            self.assertIn(token, body)


class _Handler(BaseHTTPRequestHandler):
    payload = {"segments": [{"start": 0.0, "end": 2.0, "text": "在线结果"}]}

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        self.rfile.read(length)
        body = json.dumps(self.payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class OpenAICompatHttpTests(unittest.TestCase):
    def test_transcribe_file_via_mock_server(self):
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "a.mp3"
            audio.write_bytes(b"FAKE")
            server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{server.server_port}"
                engine = _engine(settings={"base_url": base, "api_key": "k", "model": "m"})
                segments = engine.transcribe_file(audio, progress=lambda *a, **k: None)
            finally:
                server.shutdown()
                server.server_close()
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0][2], "在线结果")
        self.assertEqual(segments[0][1], "00:00:02.000")

    def test_transcription_pipeline_branches_to_online(self):
        from audio_transcript.transcription import transcribe

        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "a.mp3"
            audio.write_bytes(b"FAKE")
            server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{server.server_port}"
                engine = _engine(settings={"base_url": base, "api_key": "k", "model": "m"})
                segments = transcribe(audio, engine, progress=lambda *a, **k: None)
            finally:
                server.shutdown()
                server.server_close()
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0][2], "在线结果")


if __name__ == "__main__":
    unittest.main()
