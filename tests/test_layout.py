import unittest

from audio_transcript import paths


class LayoutTests(unittest.TestCase):
    def test_required_paths_exist(self):
        expected = [
            paths.PACKAGE_DIR / "__main__.py",
            paths.WEB_DIR / "workbench.html",
            paths.WEB_DIR / "transcript.html",
            paths.PROJECT_ROOT / "demo",
        ]
        missing = [str(path) for path in expected if not path.exists()]
        self.assertEqual(missing, [], f"missing required paths: {missing}")

    def test_generated_templates_are_not_in_root(self):
        self.assertFalse((paths.PROJECT_ROOT / "workbench.html").exists())
        self.assertFalse((paths.PROJECT_ROOT / "listen_along.html").exists())


if __name__ == "__main__":
    unittest.main()
