using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;
class CoronaHDR {
    static int Main() {
        string root = AppDomain.CurrentDomain.BaseDirectory;
#if PORTABLE
        root = Path.Combine(Path.GetTempPath(), "CH-" + Guid.NewGuid().ToString("N"));
#endif
        try {
#if PORTABLE
            using (var stream = typeof(CoronaHDR).Assembly.GetManifestResourceStream("bundle"))
            using (var zip = new System.IO.Compression.ZipArchive(stream)) {
                System.IO.Compression.ZipFileExtensions.ExtractToDirectory(zip, root);
            }
#endif
            var info = new ProcessStartInfo(Path.Combine(root, @"runtime\python.exe"), "-I -X utf8 -c \"from coronahdr import main; main()\"");
#if PORTABLE
            info.Arguments = "-B " + info.Arguments;
#endif
            info.UseShellExecute = false;
            info.CreateNoWindow = true;
            info.RedirectStandardError = true;
            info.StandardErrorEncoding = System.Text.Encoding.UTF8;
            using (var app = Process.Start(info)) {
                string errors = app.StandardError.ReadToEnd();
                app.WaitForExit();
                if (app.ExitCode != 0) MessageBox.Show(errors, "CoronaHDR");
                return app.ExitCode;
            }
        } catch (Exception e) { MessageBox.Show(e.Message, "CoronaHDR"); return 1; }
#if PORTABLE
        finally {
            try { Directory.Delete(root, true); }
            catch (IOException) {}
            catch (UnauthorizedAccessException) {}
        }
#endif
    }
}
