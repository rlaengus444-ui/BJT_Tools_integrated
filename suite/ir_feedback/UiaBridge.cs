// Built once for the external module. Never loaded into the BinderJet process.
using System;
using System.ComponentModel;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Windows.Automation;

public enum BinderJetWaitPolicy
{
    Bounded,
    WaitForResponse
}

// Only standard system messages. Callers must validate their HWNDs before and after sending.
internal static class BinderJetSynchronousMessage
{
    [DllImport("kernel32.dll")]
    private static extern void SetLastError(uint error);

    [DllImport("user32.dll", EntryPoint = "SendMessageW", ExactSpelling = true, SetLastError = true)]
    private static extern IntPtr SendHandles(IntPtr window, uint message, IntPtr wParam, IntPtr lParam);

    [DllImport("user32.dll", EntryPoint = "SendMessageW", ExactSpelling = true, CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern IntPtr SendTextRead(IntPtr window, uint message, IntPtr capacity, StringBuilder text);

    [DllImport("user32.dll", EntryPoint = "SendMessageW", ExactSpelling = true, CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern IntPtr SendTextWrite(IntPtr window, uint message, IntPtr unused, string text);

    private static IntPtr CheckResult(IntPtr result)
    {
        int error = Marshal.GetLastWin32Error();
        // A zero LRESULT is valid for WM_NULL, button notifications and empty text.
        if (result == IntPtr.Zero && error != 0) throw new Win32Exception(error);
        return result;
    }

    internal static void Send(IntPtr window, uint message, IntPtr wParam, IntPtr lParam)
    {
        SetLastError(0);
        CheckResult(SendHandles(window, message, wParam, lParam));
    }

    internal static ulong ReadText(IntPtr window, StringBuilder text)
    {
        SetLastError(0);
        IntPtr result = CheckResult(SendTextRead(window, 0x000D, new IntPtr(text.Capacity), text));
        return unchecked((ulong)result.ToInt64());
    }

    internal static bool SetText(IntPtr window, string text)
    {
        SetLastError(0);
        return CheckResult(SendTextWrite(window, 0x000C, IntPtr.Zero, text)) != IntPtr.Zero;
    }
}

public static class BinderJetUiAutomationInitialization
{
    [MethodImpl(MethodImplOptions.NoInlining)]
    public static void Initialize()
    {
        ClientSettings.RegisterClientSideProviders(new ClientSideProviderDescription[0]);
    }
}
