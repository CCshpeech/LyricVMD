LyricVMD 1.0.0 · Windows 64 位绿色版

1. 完整解压 ZIP 到有写权限的目录，双击 LyricVMD.exe。可以直接使用中文、
   日文与含空格的路径。窗口右上可实时切换中文、日本語、English。
2. 首次打开「模型与环境」，下载或导入模型。中文和日语歌声可使用 SOFA
   源码与对应歌声模型。英语、韩语和混语使用 MMS_FA。导入已分离人声 WAV
   时可以跳过 Demucs。MP3、FLAC、M4A 和 MP4 使用 FFmpeg。
3. 拖入音频和歌词，导出 30 fps 的表情 VMD。已有 Whisper small 时，可以
   创建歌词草稿，校对后勾选确认。把歌词、音频和 VMD 放在相同时间轴，
   在 MMD 里加载适用于目标模型的表情 VMD。
4. 在「预览与微调」中点字跳转音频，改时间、母音或禁用事件，再次导出。
   可先拖入 PMX 检查 あ・い・う・え・お，以及可选的 ん。

便携版随附 CPU 运行时。自动模式可使用配置中的兼容 CUDA Python，或
runtime-cuda\python.exe。Windows 显卡驱动本身无法给 CPU 版 PyTorch 加速。
ZIP 不含 SOFA、Demucs、MMS_FA 或 Whisper 权重。下载后可断网使用。
程序、CPU 运行时和数据目录需要写权限。默认在 cache 保存工作数据，
在 output 保存 VMD。需要迁移时复制整个目录。FFmpeg 可从模型页下载、
导入，或放到 tools\ffmpeg.exe，也支持系统 PATH。

许可证和借物表见 LICENSE.txt 与 CREDITS_借物表.txt。
