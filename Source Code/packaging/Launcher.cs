using System;
using System.ComponentModel;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Windows.Forms;

[assembly: AssemblyTitle("Video Screening")]
[assembly: AssemblyDescription("Offline video screening")]
[assembly: AssemblyProduct("Video Screening")]
[assembly: AssemblyVersion("1.0.0.0")]

internal static class Launcher
{
    const string Trailer = "VideoScreening/1 ";
    static string Exe = Assembly.GetExecutingAssembly().Location;
    static readonly string Home = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "CapstoneScreening");

    [STAThread]
    public static int Main(string[] args)
    {
        Application.EnableVisualStyles();
        try
        {
            string id = ReadId();
            string target = Path.Combine(Home, "app", id.Substring(0, 16));
            if (!Ready(target, id))
                Prepare(target, id);
            if (args.Length == 1 && args[0] == "--prepare-only") return 0;
            var app = Path.Combine(target, "app");
            var runtime = Path.Combine(target, "runtime");
            var psi = new ProcessStartInfo(Path.Combine(runtime, "pythonw.exe"))
            {
                UseShellExecute = false,
                WorkingDirectory = app,
                Arguments = "-s -B " + Quote(Path.Combine(app, "app.py")) +
                    (args.Length == 0 ? "" : " " + String.Join(" ", args.Select(Quote)))
            };
            var env = psi.EnvironmentVariables;
            env.Remove("PYTHONHOME"); env.Remove("PYTHONPATH"); env.Remove("VIRTUAL_ENV");
            env["PATH"] = String.Join(";", runtime, Path.Combine(runtime, "DLLs"),
                Environment.SystemDirectory, Environment.GetFolderPath(Environment.SpecialFolder.Windows));
            env["PYTHONNOUSERSITE"] = "1"; env["PYTHONDONTWRITEBYTECODE"] = "1"; env["PYTHONUTF8"] = "1";
            env["SCREENING_LAUNCH_DIR"] = Path.GetDirectoryName(Exe);
            env["SCREENING_DEVICE"] = "cpu";
            env["HF_HUB_OFFLINE"] = "1"; env["TRANSFORMERS_OFFLINE"] = "1"; env["HF_HUB_DISABLE_TELEMETRY"] = "1";
            env["HF_HOME"] = Path.Combine(Home, "cache", "huggingface");
            env["YOLO_OFFLINE"] = "true"; env["YOLO_AUTOINSTALL"] = "false"; env["YOLO_CONFIG_DIR"] = Path.Combine(Home, "cache", "yolo");
            env["MPLCONFIGDIR"] = Path.Combine(Home, "cache", "matplotlib");
            string threads = Math.Max(1, Math.Min(4, Environment.ProcessorCount)).ToString();
            env["OMP_NUM_THREADS"] = threads; env["MKL_NUM_THREADS"] = threads; env["OPENBLAS_NUM_THREADS"] = threads;
            Process.Start(psi);
            return 0;
        }
        catch (Exception error)
        {
            MessageBox.Show("Video Screening could not start.\r\n\r\n" + error.GetBaseException().Message,
                "Video Screening", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }

    static string ReadId()
    {
        byte[] data = new byte[Trailer.Length + 64];
        using (var f = File.OpenRead(Exe))
        {
            f.Seek(-data.Length, SeekOrigin.End);
            if (f.Read(data, 0, data.Length) != data.Length) throw new InvalidDataException("Incomplete application file.");
        }
        string text = Encoding.ASCII.GetString(data);
        if (!text.StartsWith(Trailer, StringComparison.Ordinal) || !Regex.IsMatch(text.Substring(Trailer.Length), "^[a-f0-9]{64}$"))
            throw new InvalidDataException("The application file is incomplete. Copy the entire .exe again.");
        return text.Substring(Trailer.Length);
    }

    static bool Ready(string target, string id)
    {
        string marker = Path.Combine(target, "release.id");
        return File.Exists(marker) && File.ReadAllText(marker) == id && File.Exists(Path.Combine(target, "runtime", "pythonw.exe"))
            && File.Exists(Path.Combine(target, "app", "app.py"));
    }

    static void Prepare(string target, string id)
    {
        Exception failure = null;
        using (var form = new Form { Text = "Video Screening", ClientSize = new Size(452, 136), StartPosition = FormStartPosition.CenterScreen,
               FormBorderStyle = FormBorderStyle.FixedDialog, MinimizeBox = false, MaximizeBox = false, ControlBox=false,
               Font = new Font("Segoe UI", 10), Icon = Icon.ExtractAssociatedIcon(Exe) })
        using (var worker = new BackgroundWorker { WorkerReportsProgress = true })
        {
            var title = new Label { Text = "Preparing offline video screening", Left = 18, Top = 14, AutoSize = true, Font = new Font("Segoe UI", 13, FontStyle.Bold) };
            var message = new Label { Text = "Setting up the included models on this computer for first use.", Left=18, Top=49, AutoSize=true };
            var bar = new ProgressBar { Left=19, Top=86, Width=414, Height=18, Minimum=0, Maximum=100 };
            form.Controls.AddRange(new Control[]{title, message, bar});
            worker.DoWork += delegate {
                using (var guard = new Mutex(false, @"Local\CapstoneScreening-" + id))
                {
                    try { guard.WaitOne(); } catch (AbandonedMutexException) { }
                    try { if (!Ready(target,id)) Extract(target,id,worker); }
                    finally { guard.ReleaseMutex(); }
                }
            };
            worker.ProgressChanged += delegate(object sender, ProgressChangedEventArgs e) { bar.Value = e.ProgressPercentage; };
            worker.RunWorkerCompleted += delegate(object sender, RunWorkerCompletedEventArgs e) { failure = e.Error; form.Close(); };
            form.Shown += delegate { worker.RunWorkerAsync(); };
            form.ShowDialog();
        }
        if (failure != null) throw failure;
    }

    static void Extract(string target, string id, BackgroundWorker progress)
    {
        string parent = Path.GetDirectoryName(target);
        Directory.CreateDirectory(parent);
        string staging = Path.Combine(parent, ".unpacking-" + Guid.NewGuid().ToString("N").Substring(0, 9));
        Directory.CreateDirectory(staging);
        string allowed = Path.GetFullPath(staging) + Path.DirectorySeparatorChar;
        try
        {
            using (var binary = File.OpenRead(Exe))
            using (var archive = new ZipArchive(binary, ZipArchiveMode.Read))
            {
                var hashes = new Dictionary<string,string>(StringComparer.Ordinal);
                var index = archive.GetEntry("bundle.sha256");
                if (index == null) throw new InvalidDataException("Missing package index.");
                using (var source=index.Open())
                using (var tmp=new MemoryStream())
                using (var sha=SHA256.Create())
                {
                    source.CopyTo(tmp);
                    if (Hex(sha.ComputeHash(tmp.ToArray()))!=id) throw new InvalidDataException("The package index is damaged.");
                    foreach (string line in Encoding.UTF8.GetString(tmp.ToArray()).Split(new[]{'\n'},StringSplitOptions.RemoveEmptyEntries))
                        hashes.Add(line.Substring(66),line.Substring(0,64));
                }
                long total = archive.Entries.Sum(x => x.Length);
                var drive = new DriveInfo(Path.GetPathRoot(parent));
                if (drive.AvailableFreeSpace < total + 16777216L)
                    throw new IOException("First use needs about " + Math.Ceiling(total / 1073741824.0) + " GB of free space on " + drive.Name);
                long written = 0; int last = -1;
                byte[] buffer = new byte[131072];
                foreach (var entry in archive.Entries)
                {
                    if (entry.FullName=="bundle.sha256") continue;
                    string expected;
                    if (!hashes.TryGetValue(entry.FullName,out expected)) throw new InvalidDataException("Unknown file inside application.");
                    if (entry.FullName.IndexOf(':') >= 0) throw new InvalidDataException("Invalid archive entry.");
                    string file = Path.GetFullPath(Path.Combine(staging, entry.FullName.Replace('/',Path.DirectorySeparatorChar)));
                    if (!file.StartsWith(allowed,StringComparison.OrdinalIgnoreCase)) throw new InvalidDataException("Invalid archive path.");
                    Directory.CreateDirectory(Path.GetDirectoryName(file));
                    long size = 0;
                    using (var input = entry.Open())
                    using (var output = new FileStream(file, FileMode.CreateNew, FileAccess.Write, FileShare.None))
                    using (var sha=SHA256.Create())
                    {
                        int n;
                        while ((n = input.Read(buffer,0,buffer.Length)) != 0)
                        {
                            output.Write(buffer,0,n); sha.TransformBlock(buffer,0,n,null,0); written+=n; size+=n;
                            int value=(int)(100.0*written/Math.Max(1,total));
                            if (last!=value) {progress.ReportProgress(value); last=value;}
                        }
                        sha.TransformFinalBlock(buffer,0,0);
                        if (Hex(sha.Hash)!=expected) throw new InvalidDataException("A bundled file is damaged: " + entry.Name);
                    }
                    if (size != entry.Length) throw new InvalidDataException("Incomplete file inside the application.");
                    hashes.Remove(entry.FullName);
                }
                if (hashes.Count!=0) throw new InvalidDataException("Missing files inside application.");
            }
            if (!File.Exists(Path.Combine(staging,"app","app.py")) || !File.Exists(Path.Combine(staging,"runtime","pythonw.exe")))
                throw new InvalidDataException("The application payload is incomplete.");
            File.WriteAllText(Path.Combine(staging,"release.id"), id);
            if (Directory.Exists(target))
                Directory.Move(target, target + ".incomplete-" + Guid.NewGuid().ToString("N").Substring(0, 8));
            Directory.Move(staging,target);
        }
        finally { if (Directory.Exists(staging)) Directory.Delete(staging,true); }
    }

    static string Hex(byte[] value) {return BitConverter.ToString(value).Replace("-","").ToLowerInvariant();}

    static string Quote(string arg)
    {
        var result = new StringBuilder("\""); int slash = 0;
        foreach (char c in arg)
        {
            if (c == '\\') {slash++; continue;}
            if (c == '"') result.Append('\\',slash*2+1);
            else result.Append('\\',slash);
            result.Append(c); slash=0;
        }
        return result.Append('\\',slash*2).Append('"').ToString();
    }
}
