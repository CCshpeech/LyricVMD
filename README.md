# LyricVMD

**Lyrics-aligned, energy-driven, jitter-free MMD lip-sync VMD generator for Chinese, Japanese, English, and Korean vocals.**

中 / 日 / 英 / 韩四语歌声歌词对齐 MMD 口型 VMD 生成工具。默认采用**「人声能量定开合 + 歌词轻上色 + 稳口死区」**方案：开合时机和张口幅度紧跟分离人声响度（0 帧延迟、不漏张嘴），歌词强制对齐只负责在中性张口上叠加克制的元音倾向，并限制 `い`/`う` 形变上限与长音颤音抖动，输出稀疏、易手修的 MMD 表情 VMD。

## 核心特点 / Highlights

- **响度定开合，歌词定元音（Energy-driven opening + lyric vowel tinting）**：把开口曲线与元音形状解耦。即使个别字对齐置信度偏低或缺少歌词，嘴巴仍随分离人声自然开合，不会唱着歌突然闭嘴；间奏与换气段保持闭合。
- **不挤脸、不抖嘴（Natural deformation caps & anti-jitter deadband）**：概括为 MMD 模型通用的 `あ・い・う・え・お` 五个基础口型，独立限制 `い`（≤ 0.26）与 `う`（≤ 0.23）上限避免挤脸；内置开口稳口死区（`--opening-deadband`，默认 `0.12`），消除长音颤音导致的频繁抖动，同时保持起音张口与句末闭嘴 0 帧延迟。
- **中 / 日 / 英 / 韩四语与混语支持（CJKE + mixed-language singing）**：独立语言包处理 G2P 与音韵规则，支持中文/日语 SOFA 歌声强制对齐与 TorchAudio MMS_FA 多语兜底，支持纯文本、LRC、增强 LRC、YRC、JSON 及行内读音覆盖。
- **分阶段可续跑 + 稀疏关键帧（Staged, resumable & hand-editable）**：流水线 `separate → prepare → align → evidence → events → curves → keys → vmd` 逐阶段落盘，可随时手动修改 `events.json` 并从 `curves` 续跑；导出稀疏线性关键帧 VMD，方便直接导入 MMD 二次手修。

---

## 环境安装 / Installation (Windows / Python 3.11)

先确认系统已安装 Python 3.11 与 FFmpeg（`Get-Command ffmpeg` 可找到）。建议使用独立虚拟环境：

```powershell
$work = ".\work" # 可设为任意纯英文工作目录
New-Item -ItemType Directory -Force $work | Out-Null

py -3.11 -B -m venv "$work\venv"
$python = "$work\venv\Scripts\python.exe"
& $python -B -m pip install -r requirements-windows.txt
```

如需运行韩语 G2P（`g2pk2`），额外下载 NLTK `cmudict` 数据包：

```powershell
$env:NLTK_DATA = "$work\nltk"
New-Item -ItemType Directory -Force "$env:NLTK_DATA\corpora" | Out-Null
Invoke-WebRequest -UseBasicParsing `
  "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/cmudict.zip" `
  -OutFile "$env:NLTK_DATA\corpora\cmudict.zip"
```

---

## 语言与对齐后端 / Languages & Backends

| `--language` | 发音前端 (G2P) | 首选对齐与备用 |
| --- | --- | --- |
| `cmn` | `pypinyin`（支持带声调数字的读音覆盖） | [SOFA](https://github.com/qiuqiao/SOFA/releases/tag/v1.0.1) Mandarin singing，TorchAudio MMS_FA 辅助/备用 |
| `jpn` | `pyopenjtalk-plus`（按假名拍切分） | [SOFA Japanese (`akm_ja_v001`)](https://github.com/ariikamusic/SOFA_Models/releases/tag/akm_ja_v001)，MMS_FA 备用 |
| `eng` | CMUdict（音节、重音与双元音） | TorchAudio MMS_FA（另支持 `--backend sofa-eng` 搭配 [SOFA English](https://github.com/spicytigermeat/SOFA-Models/releases/tag/v0.0.5)） |
| `kor` | `g2pk2` + MeCab（连音与音变后取声韵母） | [TorchAudio MMS_FA](https://docs.pytorch.org/audio/2.5.0/tutorials/forced_alignment_for_multilingual_data_tutorial.html) |

---

## 快速上手 / Quick Start

### 1. 对一首新歌运行完整流水线

中/日语使用 SOFA 歌声模型时传入 `--sofa-source` 与 `--checkpoint`；英/韩语或无 SOFA 模型时传入 `--backend mms`。若已有与原声同零点的分离人声，可直接传 `--vocals` 跳过 Demucs 分离：

```powershell
# 中文 / 日语（SOFA 歌声对齐）
& $python -B lyrics_lipsync.py run `
  --language cmn `
  --audio mix.wav `
  --lyrics lyrics.lrc `
  --work-dir .\work\my-song `
  --sofa-source .\models\SOFA `
  --checkpoint .\models\mandarin.ckpt `
  --fps 30

# 英语 / 韩语（MMS_FA，无需 SOFA）
& $python -B lyrics_lipsync.py run `
  --language eng `
  --audio mix.wav `
  --lyrics lyrics.lrc `
  --backend mms `
  --work-dir .\work\my-eng-song `
  --fps 30
```

只导出指定帧范围的试点段可加 `--range FIRST LAST`；锁定工程末帧可加 `--last-frame LAST`。

### 2. 默认预设与核心参数

- 默认：`--preset simplified --color-strength 0.35 --opening-deadband 0.12`
  - `--color-strength`（`0`–`1`，默认 `0.35`）：元音上色强度。`0` 为纯中性张口，`0.35` 为自然轻上色，`0.55` / `0.75` 为更强元音辨识度。
  - `--opening-deadband`（`0`–`0.5`，默认 `0.12`）：张口后的稳口死区宽度。开口后幅度波动落在该范围内时保持平稳不抖，起音张口与句末闭嘴仍保持 0 帧延迟；设为 `0` 关闭。
  - `--diphthongs`：默认关闭复韵母尾滑以减少形变；需要时可加该参数开启。
  - `--preset detailed`：切换到细粒度音素时间线模式（保留双唇完全闭嘴、入尾滑动、鼻音与辅音姿势）。
  - `--model`：指定 PMX 通道配置文件（默认 [model_sees.json](model_sees.json)，可自定义表情名、各通道上限、80/100/120 强度预设与提前量 `--lead`）。

### 3. 歌词格式与手改续跑

- 支持 UTF-8 纯文本、普通 LRC、带 `<mm:ss.xx>` 的增强 LRC、文本 YRC 及 JSON（可含 `singer`、`vocal_texture: "spoken"`、`start_sec`、`end_sec`、`segments`）。
- 假名与谚文自动识别，拉丁字母按英文处理，汉字跟随主语言；行内支持读音覆盖，例如：`{{運命|さだめ|jpn}}`、`{{Miku|M IY1 K UW0|eng}}`、`{{乐|yue4|cmn}}`。
- 手动编辑 `events.json`（修改 `start_sec`、`end_sec`、`color_family`，并将 `source` 设为 `manual`，或加 `disabled: true`）后，直接从曲线阶段续跑即可，无需重新分离和对齐：

```powershell
& $python -B lyrics_lipsync.py run `
  --resume-from curves `
  --previous-job .\work\my-song `
  --work-dir .\work\my-song-revised `
  --events .\work\my-song\events_edited.json
```

- 没有歌词时可先用本地 Whisper 模型生成带 `unreviewed` 标记的草稿，人工校对改为 `reviewed` 后再进入 `prepare`：

```powershell
& $python -B lyrics_lipsync.py draft --audio mix.wav --whisper-model .\models\whisper --language jpn --whisper-language ja --output draft.json
```

---

## MMD 导入说明 / MMD Import Notes

1. 在 MMD 中选中目标模型，先删除原有的 `あ・い・う・え・お` 五条口型关键帧。
2. 回到第 0 帧，读入生成的 `mouth.vmd`（本工具导出纯表情 VMD，0 根骨骼，默认 30 fps 原曲绝对帧）。
3. 若部分旧版 MMD 在当前工程导入表情后偶发闪退，可在新开 MMD 窗口中载入模型、读入该 VMD 并另存一次即可。

---

## 自动化测试 / Tests

```powershell
# 四语规则、混语、时间先验、简化包络与稳口死区回归测试
& $python -B test_languages.py -v

# 合成音频端到端回归（细致模式声学闭合、稀疏关键帧、VMD 读回与手改保留）
& $python -B test_regression.py --work-dir .\work\test-reg
```

---

## 致谢与参考 / Acknowledgements

- **[Hiragana-LipSync](https://github.com/hatoghx/Hiragana-LipSync)**（MIT License）：在自适应能量门限、形状数上限、线性误差稀疏删键与 VMD 表情写入格式方面提供了重要参考。
- **[MMD-Mouth-BlenderScript](https://github.com/MARK42IRPC/MMD-Mouth-BlenderScript)**（commit `a8653455281136b5cd04041d6cd1850c3be1f589`）：参考了事件时间线、35/55 ms 起收包络与曲目频谱模板的设计思路；鉴于原提交未声明许可证，LyricVMD 中所有相关逻辑均为独立编写实现。
- **[SOFA](https://github.com/qiuqiao/SOFA)**、**[TorchAudio MMS_FA](https://docs.pytorch.org/audio/2.5.0/tutorials/forced_alignment_for_multilingual_data_tutorial.html)**、**Demucs**、`pypinyin`、`pyopenjtalk-plus`、`g2pk2`。
- MMD 动捕与口型工作流实践参考与署名保留：**[@析析的盐](https://space.bilibili.com/517416987)**。

## License

[MIT](LICENSE)

## Windows desktop

Run the extracted portable distribution using `LyricVMD.exe`. The Models & Tools page
can download verified upstream assets or use files already on the PC. See the
three READMEs included with the distribution. The desktop server binds to
`127.0.0.1` and uses a per-launch token. Audio and lyrics are processed locally.

Paste plain text or LRC, drop TXT/LRC/YRC/JSON, search by title and optional artist,
or make a local Whisper draft. Song search sends the title and optional artist to
LRCLIB. Without lyrics, choose energy-only mode to export a neutral mouth curve
with the same 30 fps timeline. Providing a separated vocal WAV makes this mode
independent of model downloads. [LRCLIB API](https://lrclib.net/docs)

Build using `packaging/build_portable.ps1 -BuildPython <python.exe>` on Windows x64
with Python 3.11 and Visual Studio C++ redistributable files. Use `-SeedSitePackages`
to build from a matching offline CPU environment. The build directory defaults to
`D:\MMDWork\LyricVMD-app-build` and accepts an override on a non-C: drive.
`packaging/install_local.ps1` can deploy the built ZIP with a separate local model
configuration and a Windows shortcut. `packaging/verify_portable.ps1` exercises a
fresh extraction from a multilingual path with the dependency environment cleared.

For automation, launch with `--no-browser --port <port>`. Read the URL and token
from `cache/listen-<port>.json`. Send the token via `X-LyricVMD-Token` and use an
authenticated `POST /api/shutdown` with an empty JSON object to stop the app.
