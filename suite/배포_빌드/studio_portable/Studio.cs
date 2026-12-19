using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;
using System.Reflection;
[assembly: AssemblyTitle("BJT Studio")]
[assembly: AssemblyVersion("1.15.0.0")]
[assembly: AssemblyFileVersion("1.15.0.0")]
class Studio {
    [STAThread] static int Main(string[] args) {
        try {
            string folder=AppDomain.CurrentDomain.BaseDirectory;
            string suite=Path.Combine(folder,"suite");
            string target=Path.Combine(suite,"portable_start.py");
            string runtime=Path.Combine(folder,"runtime",args.Length==0?"pythonw.exe":"python.exe");
            if(!File.Exists(target)||!File.Exists(runtime)) throw new IOException("ZIP 전체를 새 폴더에 풀어 주세요.");
            var launch=new ProcessStartInfo(runtime,"-I -B -X utf8 \""+target+"\"") {
                WorkingDirectory=suite,UseShellExecute=false,CreateNoWindow=args.Length==0
            };
            foreach(string key in new[]{"PYTHONHOME","PYTHONPATH","TCL_LIBRARY","TK_LIBRARY","VIRTUAL_ENV","CONDA_PREFIX","BJT_SEM_PYTHON"})
                launch.EnvironmentVariables.Remove(key);
            launch.EnvironmentVariables["BJT_STUDIO_ARGC"]=args.Length.ToString();
            for(int i=0;i<args.Length;i++) launch.EnvironmentVariables["BJT_STUDIO_ARG"+i]=args[i];
            using(var p=Process.Start(launch)){p.WaitForExit();return p.ExitCode;}
        } catch(Exception e) {
            if(args.Length==0) MessageBox.Show(e.Message,"BJT Studio");
            else Console.Error.WriteLine(e.Message);
            return 1;
        }
    }
}
