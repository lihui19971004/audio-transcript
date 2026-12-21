# 录音工作台

把长录音变成可搜索、可点击回听的文稿。左侧管理录音，中间跟听原文，右侧看 AI 总结。支持倍速、章节导航、历史版本、QA 重点标记和 PNG 长图导出。

[下载 ZIP](https://github.com/lihui19971004/audio-transcript/archive/refs/heads/main.zip) · [Python 下载](https://www.python.org/downloads/) · [FFmpeg 下载](https://ffmpeg.org/download.html)

## 先试一遍（无需密钥）

1. 安装 Python 3.11 或更高版本。Windows 安装时勾选 Add Python to PATH。
2. 下载 ZIP 并完整解压到可写目录。在 Windows 双击 **打开录音工作台.cmd**。macOS 或 Linux 在解压目录运行 `python3 -m audio_transcript --open`。
3. 保持终端开启，访问 http://127.0.0.1:8766/ 。若端口已占用，可在项目目录执行 `python -m audio_transcript --port 8767 --open`。
4. 打开 **小宇宙 → 不会就问 → 第 5 期《对话朱宁：AI泡沫何时破，会重演1929股灾吗？》**。点「章节速览」→「泡沫的历史相似性」，从约 01:10 开始回听。可直接复制总结全文或保存 PNG。

演示只包含这一期及其预生成文稿、章节和结构化总结。首次启动会在项目目录下创建 audio 工作副本。演示音频归节目权利人所有，软件许可不涵盖节目内容。机器转写和总结可能有误，请以原音为准。

## 处理自己的录音

安装 FFmpeg 并加入 PATH，确认 `ffmpeg -version` 和 `ffprobe -version` 能运行。在项目目录打开终端安装依赖。Windows 推荐使用 Python 3.11 或 3.12。

```powershell
python -m venv .venv-funasr
.\.venv-funasr\Scripts\python.exe -m pip install -r requirements.txt
```

macOS / Linux 请用 `python3 -m venv .venv-funasr`，随后执行 `source .venv-funasr/bin/activate` 和 `python -m pip install -r requirements.txt`，启动时保持虚拟环境激活。

- 重新启动工作台，在「设置 → 语音模型」下载 SenseVoice，完成后点击「上传音频 / 视频」，选择 MP3、M4A 或 WAV，选择模型并开始转录。
- 在「设置 → AI 总结模型」添加自己的模型、接口地址和密钥，选择结构化总结或 QA 总结，点击「生成总结」。模型服务可能收费。
- 点击文稿定位原音。切换文稿或总结历史可查看不同版本。播放进度与重点标记保存在当前浏览器。
- 退出时在终端按 Ctrl+C。升级前请备份 audio 文件夹，包含隐藏的历史数据库。

## 导入视频

点击「上传音频 / 视频」，可选 MP4、MOV、M4V、MKV、WebM、AVI、WMV、FLV、MPEG、MPG、TS、MTS、M2TS 或 3GP。单文件最大 2 GB，需要 FFmpeg。工作台在本机提取第一条音轨，保存为同名 M4A（AAC），可照常转录、生成章节和总结。源视频不变，转换结束或失败时清理临时文件。请预留临时存储空间。如已有同名 M4A，请改名后再导入。局域网访问仍为只读。

## 数据说明

默认仅监听本机。离线转录在本地处理，使用在线转录会发送音频，生成在线总结会发送文稿。请确认有权处理相关资料。不要公开 audio、模型配置、密钥或使用日志。demo 是公开示例目录，请勿往其中添加私人文件。

运行测试：`python -m unittest discover -s tests`。
