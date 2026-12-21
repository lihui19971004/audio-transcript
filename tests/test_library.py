import tempfile
import unittest
from pathlib import Path

from audio_transcript import history, library


class LibraryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.audio = self.root / "test.mp3"
        self.audio.touch()
        self.folder = self.root / "A" / "B"
        self.folder.mkdir(parents=True)

    def test_move_rename_search_and_delete(self):
        draft = history.save(self.audio, {"rows": [{"text": "Hello world"}]})
        history.save(self.audio, [{"question": "sample", "answer": "TEST"}], parent=draft)
        self.audio.with_suffix(".txt").touch()
        page = self.root / "test.mp3__SenseVoice__zh__约110字__v2.html"
        page.write_text('<audio src="test.mp3">')
        cache = self.root / "test.mp3.123456abcdef.transcript.json"
        cache.touch()
        unrelated = self.root / "test.mp3.unrelated.txt"
        unrelated.touch()
        target = self.folder / "new.mp3"
        library.relocate(self.audio, self.folder / self.audio.name)
        library.relocate(self.folder / self.audio.name, target)
        self.assertEqual(library.scan(self.root)[0], ["A/B/new.mp3"])
        self.assertIn('src="new.mp3"', next(self.folder.glob("*.html")).read_text())
        self.assertEqual(library.matches(target, "hello")[0]["draft"], draft)
        self.assertTrue(library.matches(target, "test")[0]["review"])
        info = library.preview(target)
        self.assertEqual(len(info["files"]), 4)
        self.assertEqual(info["versions"], 2)
        with self.assertRaises(ValueError):
            library.remove(target, "invalid")
        library.remove(target, info["token"])
        self.assertTrue(unrelated.exists())
        self.assertFalse(target.exists())
        self.assertEqual(history.versions(target), [])
        self.assertEqual(history.versions(self.audio), [])

    def test_move_folder_tree_and_restore_to_root(self):
        audio = self.folder / "sample.wav"
        audio.touch()
        draft = history.save(audio, {"rows": [{"text": "hello"}]})
        review = history.save(audio, "notes", parent=draft)
        (self.root / "C").mkdir()
        for source, parent, expected in [("A", "C", "C/A"), ("C/A", "", "A")]:
            self.assertEqual(library.move_folder(self.root, source, parent), expected)
            moved = self.root / expected / "B" / audio.name
            self.assertTrue(moved.exists())
            self.assertEqual(history.read(moved, review, draft)[1], "notes")

    def test_delete_folder_requires_matching_preview(self):
        audio = self.folder / "nested.wav"
        audio.touch()
        history.save(audio, {"rows": []})
        info = library.folder_preview(self.root, "A")
        self.assertEqual(info["recordings"], 1)
        self.assertIn("B/.history.sqlite3", info["files"])
        for key in ("", "..", "../A"):
            with self.assertRaises(ValueError):
                library.delete_folder(self.root, key, info["token"])
        (self.folder / "notes.txt").touch()
        with self.assertRaises(ValueError):
            library.delete_folder(self.root, "A", info["token"])
        self.assertTrue(audio.exists())
        library.delete_folder(self.root, "A", library.folder_preview(self.root, "A")["token"])
        self.assertFalse((self.root / "A").exists())
        self.assertTrue(self.audio.exists())

    def test_empty_folder(self):
        token = library.folder_preview(self.root, "A/B")["token"]
        library.delete_folder(self.root, "A/B", token)
        self.assertFalse(self.folder.exists())
        self.assertTrue(self.folder.parent.exists())

    def test_rename_folder(self):
        audio = self.folder / "demo.wav"
        audio.touch()
        draft = history.save(audio, {"rows": []})
        review = history.save(audio, "notes", parent=draft)
        for source, name in [("", "X"), ("A", "../X"), ("A", "test.mp3"), ("A/B", "")]:
            with self.assertRaises(ValueError):
                library.rename_folder(self.root, source, name)
        self.assertEqual(library.rename_folder(self.root, "A", "课程"), "课程")
        self.assertEqual(library.rename_folder(self.root, "课程/B", "笔记"), "课程/笔记")
        moved = self.root / "课程/笔记/demo.wav"
        self.assertTrue(moved.exists())
        self.assertEqual(history.read(moved, review, draft)[1], "notes")

    def test_invalid_folder_moves(self):
        (self.root / "C" / "A").mkdir(parents=True)
        for source, parent in [("", "C"), ("A", "A"), ("A", "A/B"), ("A", "C"), ("A", "..")]:
            with self.assertRaises(ValueError):
                library.move_folder(self.root, source, parent)
        self.assertTrue(self.folder.exists())

    def test_paths_and_conflicts(self):
        for key in ("../test.mp3", "A/../../test.mp3", "C:/test.mp3", "A//test.mp3"):
            with self.assertRaises(ValueError):
                library.locate(self.root, key)
        other = self.folder / self.audio.name
        other.touch()
        with self.assertRaises(ValueError):
            library.relocate(self.audio, other)
        self.assertTrue(self.audio.exists())
        self.audio.with_suffix(".wav").touch()
        self.audio.with_suffix(".txt").touch()
        self.assertEqual(library.related(self.audio), [self.audio])
