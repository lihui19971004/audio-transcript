import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from audio_transcript.summarize import (get_template, list_templates,
                                        load_custom_templates, save_custom_templates,
                                        summarize, update_template)
from audio_transcript.summarize.templates import SummaryTemplate


def _rows():
    return [{"start": 0.0, "end": 1.0, "text": "第一段内容。"}]


class SummarizeTests(unittest.TestCase):
    def test_list_templates_includes_builtin(self):
        templates = list_templates(path=Path("/nonexistent/templates.json"))
        ids = [t["id"] for t in templates]
        self.assertEqual(ids, ["qa", "xunfei", "chapters", "deep"])
        for item in templates:
            self.assertEqual(item["prompt"], get_template(item["id"]).prompt)
        for heading in ("核心洞察", "关键数据", "过程与转折", "趋势、挑战"):
            self.assertIn(heading, templates[1]["prompt"])

    def test_get_template(self):
        self.assertEqual(get_template("qa").format, "json")
        self.assertEqual(get_template("xunfei").format, "markdown")
        with self.assertRaises(ValueError):
            get_template("does-not-exist")

    def test_summarize_markdown(self):
        with mock.patch("audio_transcript.summarize.chat_completion", return_value="**摘要**") as cc:
            result = summarize(
                _rows(), "xunfei",
                settings={"api_key": "k", "model": "m", "base_url": "http://x"},
            )
        self.assertEqual(result, "**摘要**")
        cc.assert_called_once()
        self.assertEqual(cc.call_args.args[1], get_template("xunfei").prompt)

    def test_summarize_qa_parses_source(self):
        content = json.dumps(
            {"qa": [{"category": "分类", "question": "问题", "answer": "答案", "source": 1}]}
        )
        with mock.patch("audio_transcript.summarize.chat_completion", return_value=content):
            result = summarize(
                _rows(), "qa",
                settings={"api_key": "k", "model": "m", "base_url": "http://x"},
            )
        self.assertEqual(result[0]["question"], "问题")
        self.assertEqual(result[0]["start"], 0.0)
        self.assertEqual(result[0]["category"], "分类")

    def test_summarize_qa_invalid_raises(self):
        with mock.patch("audio_transcript.summarize.chat_completion", return_value="not json"):
            with self.assertRaises(ValueError):
                summarize(
                    _rows(), "qa",
                    settings={"api_key": "k", "model": "m", "base_url": "http://x"},
                )

    def test_custom_template_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "templates.json"
            save_custom_templates(
                [SummaryTemplate(id="mine", name="我的", description="d", prompt="总结一下", builtin=False)],
                path,
            )
            loaded = load_custom_templates(path)
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0].id, "mine")
        self.assertEqual(loaded[0].prompt, "总结一下")

    def test_custom_templates_available(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "templates.json"
            save_custom_templates(
                [SummaryTemplate(id="mine", name="我的", prompt="p", builtin=False)], path
            )
            ids = [t["id"] for t in list_templates(path)]
        self.assertIn("mine", ids)
        self.assertIn("qa", ids)

    def test_manage_templates(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "templates.json"
            key = update_template(dict(name="weekly", prompt="test"), path)["id"]
            self.assertEqual(get_template(key, path).prompt, "test")
            update_template(dict(id=key, name="weekly", prompt="new"), path)
            self.assertEqual(get_template(key, path).prompt, "new")
            for data in [dict(id="qa", delete=True), dict(name="weekly", prompt="test")]:
                with self.assertRaises(ValueError):
                    update_template(data, path)
            update_template(dict(id=key, delete=True), path)
            self.assertEqual(len(list_templates(path)), 4)

    def test_load_custom_templates_missing_file(self):
        self.assertEqual(load_custom_templates(Path("/nonexistent/templates.json")), [])


class StructuredSummaryTests(unittest.TestCase):
    """章节与一键结构化总结：时间戳由段落编号映射，不依赖模型自报时间。"""

    rows = [
        {"start": 0.0, "end": 2.0, "text": "开场"},
        {"start": 201.0, "end": 203.0, "text": "中段"},
        {"start": 397.0, "end": 400.0, "text": "结尾"},
    ]
    settings = {"api_key": "k", "model": "m", "base_url": "http://x"}

    def test_chapter_template_is_structured(self):
        template = get_template("chapters")
        self.assertEqual(template.format, "json")
        self.assertEqual(template.kind, "chapters")
        self.assertIn("source", template.prompt)

    def test_chapters_map_source_to_real_time(self):
        content = json.dumps({"chapters": [
            {"title": "开场部分", "source": 1},
            {"title": "中段分析", "source": 2},
            {"title": "结尾总结", "source": 3},
        ]}, ensure_ascii=False)
        with mock.patch("audio_transcript.summarize.chat_completion", return_value=content):
            chapters = summarize(self.rows, "chapters", self.settings)
        self.assertEqual([c["title"] for c in chapters], ["开场部分", "中段分析", "结尾总结"])
        self.assertEqual([c["start"] for c in chapters], [0.0, 201.0, 397.0])
        self.assertEqual([c["end"] for c in chapters], [201.0, 397.0, None])

    def test_chapters_drop_invalid_sources(self):
        content = json.dumps({"chapters": [
            {"title": "有效", "source": 2},
            {"title": "越界", "source": 99},
            {"title": "无来源"},
            {"title": "有效", "source": 2},
        ]}, ensure_ascii=False)
        with mock.patch("audio_transcript.summarize.chat_completion", return_value=content):
            chapters = summarize(self.rows, "chapters", self.settings)
        self.assertEqual(len(chapters), 1)
        self.assertEqual(chapters[0]["start"], 201.0)

    def test_chapters_sorted_by_time(self):
        content = json.dumps({"chapters": [
            {"title": "后", "source": 3},
            {"title": "前", "source": 1},
        ]}, ensure_ascii=False)
        with mock.patch("audio_transcript.summarize.chat_completion", return_value=content):
            chapters = summarize(self.rows, "chapters", self.settings)
        self.assertEqual([c["title"] for c in chapters], ["前", "后"])

    def test_empty_chapters_raise(self):
        with mock.patch("audio_transcript.summarize.chat_completion", return_value='{"chapters":[]}'):
            with self.assertRaises(ValueError):
                summarize(self.rows, "chapters", self.settings)

    def test_deep_template_is_structured(self):
        template = get_template("deep")
        self.assertEqual(template.format, "json")
        self.assertEqual(template.kind, "deep")

    def test_deep_returns_three_blocks(self):
        content = json.dumps({
            "summary": "一段摘要",
            "keypoints": ["要点一", " ", "要点二"],
            "chapters": [{"title": "开场", "source": 1}, {"title": "结尾", "source": 3}],
        }, ensure_ascii=False)
        with mock.patch("audio_transcript.summarize.chat_completion", return_value=content) as call:
            result = summarize(self.rows, "deep", self.settings)
        self.assertEqual(result["summary"], "一段摘要")
        self.assertEqual(result["keypoints"], ["要点一", "要点二"])
        self.assertEqual([c["start"] for c in result["chapters"]], [0.0, 397.0])
        # 结构化总结允许更长的输出
        self.assertEqual(call.call_args.kwargs["max_tokens"], 16384)
        self.assertTrue(call.call_args.kwargs["json_mode"])

    def test_deep_empty_result_raises(self):
        with mock.patch("audio_transcript.summarize.chat_completion", return_value="{}"):
            with self.assertRaises(ValueError):
                summarize(self.rows, "deep", self.settings)


if __name__ == "__main__":
    unittest.main()
