import sys
import os
import tkinter as tk

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.gui import PumpChartGenGUI

def _configure_windows_console():
    """Tránh treo tiến trình nền do QuickEdit Mode trên cmd.exe và hỗ trợ chạy dưới pythonw."""
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8", errors="replace")
    elif hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8", errors="replace")
    elif hasattr(sys.stderr, "reconfigure"):
        try:
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    if os.name == "nt":
        try:
            import ctypes
            kernel32 = ctypes.windll.kernel32
            h_stdin = kernel32.GetStdHandle(-10)  # STD_INPUT_HANDLE
            mode = ctypes.c_uint32()
            if h_stdin and kernel32.GetConsoleMode(h_stdin, ctypes.byref(mode)):
                enable_quick_edit = 0x0040
                enable_extended_flags = 0x0080
                new_mode = (mode.value & ~enable_quick_edit) | enable_extended_flags
                kernel32.SetConsoleMode(h_stdin, new_mode)
        except Exception:
            pass


def main():
    _configure_windows_console()
    root = tk.Tk()
    app = PumpChartGenGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
