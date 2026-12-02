using System;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Windows.Forms;

internal static class Launcher
{
    private static string Quote(string argument)
    {
        var text = new StringBuilder("\"");
        int escapes = 0;
        foreach (char c in argument)
        {
            if (c == '\\') { escapes++; continue; }
            text.Append('\\', c == '"' ? 2 * escapes + 1 : escapes);
            text.Append(c);
            escapes = 0;
        }
        return text.Append('\\', 2 * escapes).Append('"').ToString();
    }

    [STAThread]
    private static int Main(string[] args)
    {
        try
        {
            string root = AppDomain.CurrentDomain.BaseDirectory;
            string cache = Path.Combine(root, "cache");
            var start = new ProcessStartInfo(Path.Combine(root, "runtime", "python.exe"));
            start.WorkingDirectory = root;
            start.UseShellExecute = false;
            start.CreateNoWindow = true;
            start.Arguments = "-I -B -X utf8 " + Quote(Path.Combine(root, "app", "desktop_launcher.py"))
                + " " + String.Join(" ", Array.ConvertAll(args, Quote));
            string[,] directories = {
                {"TEMP", "tmp"}, {"TMP", "tmp"}, {"TMPDIR", "tmp"}, {"PIP_CACHE_DIR", "pip"},
                {"TORCH_HOME", "torch"}, {"HF_HOME", "huggingface"}, {"NLTK_DATA", "nltk"},
                {"XDG_CACHE_HOME", "xdg"}, {"NUMBA_CACHE_DIR", "numba"}, {"MPLCONFIGDIR", "matplotlib"},
                {"PYTHONPYCACHEPREFIX", "pycache"}, {"JOBLIB_TEMP_FOLDER", "joblib"},
                {"CUDA_CACHE_PATH", "cuda"}, {"PYTORCH_KERNEL_CACHE_PATH", "torch-kernels"},
                {"TORCHINDUCTOR_CACHE_DIR", "torchinductor"}, {"HF_HUB_CACHE", "huggingface/hub"}
            };
            for (int i = 0; i < directories.GetLength(0); i++)
            {
                string directory = Path.Combine(cache, directories[i, 1]);
                Directory.CreateDirectory(directory);
                start.EnvironmentVariables[directories[i, 0]] = directory;
            }
            start.EnvironmentVariables.Remove("PYTHONHOME");
            start.EnvironmentVariables.Remove("PYTHONPATH");
            start.EnvironmentVariables["PYTHONUTF8"] = "1";
            start.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
            start.EnvironmentVariables["PYTHONDONTWRITEBYTECODE"] = "1";
            start.EnvironmentVariables["LYRICVMD_LAUNCH_LOG"] = Path.Combine(cache, "launcher.log");
            using (Process child = Process.Start(start))
            {
                child.WaitForExit();
                return child.ExitCode;
            }
        }
        catch (Exception ex)
        {
            if (Array.IndexOf(args, "--no-browser") < 0)
                MessageBox.Show(ex.Message, "LyricVMD", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
