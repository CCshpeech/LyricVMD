LyricVMD 1.0.0 · Windows x64 portable edition

1. Extract the entire ZIP to a writable folder and double-click LyricVMD.exe.
   Use the selector at the top right for Chinese, Japanese, or English.
2. Open Models & tools. Download or import the dependencies for your song.
   Mandarin and Japanese singing can use SOFA plus the corresponding checkpoint.
   English, Korean, and mixed lyrics use MMS_FA. Use a separated vocal WAV to
   skip Demucs, and use FFmpeg to convert non-WAV inputs.
3. Drop WAV, MP3, FLAC, M4A or MP4 audio. Paste plain text or LRC, drop TXT,
   LRC, YRC or JSON, or search LRCLIB by title and optional artist. LRC
   timestamps help alignment. You can also transcribe locally with Whisper
   and review the draft in the editor.
4. Choose No lyrics to drive neutral mouth opening with the vocal envelope.
   This mode works offline with a separated vocal WAV and needs no models.
5. Export a 30 fps VMD. In Preview & edit, click an event to seek, edit its time or vowel, then
   re-export. Load the resulting morph VMD in MMD with the original audio.

The portable app includes a CPU runtime. Auto can use a compatible CUDA-enabled
Python installed as runtime-cuda\python.exe or selected in Portable settings.
Choose CPU to disable acceleration. The ZIP carries no downloadable models.
After initial setup, generation runs locally with no network connection.
Working files default to cache and VMD exports to output. To move the app,
move the entire folder. FFmpeg is available from Models, tools\ffmpeg.exe,
or PATH. Paths can include Chinese, Japanese, and spaces.

See LICENSE.txt and CREDITS_借物表.txt for licenses and credits.
