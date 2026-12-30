// Double-click launcher for the TADPro app.
// Built by launcher\build_launcher.ps1 into "..\TADPro.exe".
// It starts tadpole_behavior\.venv\Scripts\tadpole-gui.exe (no console window). If that
// environment does not exist yet, it runs `uv sync` once to create it.
using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

[assembly: System.Reflection.AssemblyTitle("TADPro")]
[assembly: System.Reflection.AssemblyDescription("SLEAP tracking + tadpole behavior analysis")]
[assembly: System.Reflection.AssemblyVersion("0.3.0.0")]

static class Launcher
{
    const string Title = "TADPro";

    [STAThread]
    static void Main()
    {
        try
        {
            string root = AppDomain.CurrentDomain.BaseDirectory;
            string pkg = Path.Combine(root, "tadpole_behavior");
            string gui = Path.Combine(pkg, ".venv", "Scripts", "tadpole-gui.exe");
            if (!Directory.Exists(pkg))
            {
                Fail("The folder 'tadpole_behavior' was not found next to this program.\n" +
                     "Keep 'TADPro.exe' in the project folder (TADPro).");
                return;
            }
            if (!File.Exists(gui))
            {
                string uv = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
                                         ".local", "bin", "uv.exe");
                if (!File.Exists(uv))
                {
                    Fail("TADPro is not set up on this computer yet.\n\nDouble-click 'Set up this computer.bat' in this " +
                         "folder:\n" + root + "\nIt installs what is missing (it needs the internet).");
                    return;
                }
                MessageBox.Show("First start on this computer: setting up the analysis environment.\n" +
                                "This takes 1-2 minutes; the app opens by itself when ready.",
                                Title, MessageBoxButtons.OK, MessageBoxIcon.Information);
                var psi = new ProcessStartInfo(uv, "sync --project \"" + pkg + "\"")
                {
                    WorkingDirectory = pkg, UseShellExecute = false, CreateNoWindow = true
                };
                using (var p = Process.Start(psi)) { p.WaitForExit(); }
                if (!File.Exists(gui))
                {
                    Fail("Setting up did not finish. Double-click 'Set up this computer.bat' in this folder; it says " +
                         "what is wrong:\n" + root);
                    return;
                }
            }
            using (var p = Process.Start(new ProcessStartInfo(gui) { WorkingDirectory = root, UseShellExecute = false }))
            {
                // an error right at the start used to pass without a word: the window simply never came
                if (p.WaitForExit(12000) && p.ExitCode != 0)
                    Fail("TADPro ended right after it started.\n\n" + Reason(pkg) + "Double-click 'Set up this computer.bat' " +
                         "in this folder: it repairs the program, your results are not touched. If TADPro still does not " +
                         "open, start 'Start TADPro (with console).bat' and pass on what it shows.\n\n" + root);
            }
        }
        catch (Exception e)
        {
            Fail(e.Message);
        }
    }

    // What Python says when the program's parts are loaded: the last line of the error, "" when they load.
    static string Reason(string pkg)
    {
        try
        {
            var psi = new ProcessStartInfo(Path.Combine(pkg, ".venv", "Scripts", "python.exe"),
                                           "-X utf8 -c \"import tadpole_behavior.gui, tadpole_behavior.webapp, webview\"")
            {
                WorkingDirectory = pkg, UseShellExecute = false, CreateNoWindow = true, RedirectStandardError = true
            };
            using (var p = Process.Start(psi))
            {
                string[] said = p.StandardError.ReadToEnd().Trim().Split('\n');
                p.WaitForExit(60000);
                string last = said[said.Length - 1].Trim();
                return last == "" || p.ExitCode == 0 ? "" : "The reason given: " + last + "\n\n";
            }
        }
        catch (Exception)
        {
            return "";
        }
    }

    static void Fail(string msg)
    {
        MessageBox.Show(msg, Title + " - could not start", MessageBoxButtons.OK, MessageBoxIcon.Error);
    }
}
