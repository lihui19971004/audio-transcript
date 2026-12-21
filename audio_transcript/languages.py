"""Language codes and their user-facing labels."""

# ``auto`` lets the model detect the language; lock it to ``zh`` for pure
# Mandarin audio, which avoids cross-lingual mis-detection on multi-lingual
# models (a common source of garbled output).
LANGUAGES = {
    "auto": "自动识别",
    "zh": "普通话",
    "en": "英语",
    "yue": "粤语",
    "ja": "日语",
    "ko": "韩语",
}

DEFAULT_LANGUAGE = "zh"
