import multiprocessing
import os
import sys
import tempfile
import traceback

if getattr(sys, "frozen", False):
    # Đặt thư mục cache Numba vào %TEMP% để librosa (@guvectorize cache=True) luôn ghi được
    # ngay cả khi người dùng đặt thư mục app ở ổ C hoặc thư mục chỉ đọc.
    _numba_cache = os.path.join(tempfile.gettempdir(), "AutoGenerateChartPIU_numba_cache")
    try:
        os.makedirs(_numba_cache, exist_ok=True)
        os.environ.setdefault("NUMBA_CACHE_DIR", _numba_cache)
    except Exception:
        pass
else:
    sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import tkinter as tk


def _configure_windows_console():
    """Tránh treo tiến trình nền do QuickEdit Mode trên cmd.exe và hỗ trợ chạy không console (.exe / pythonw)."""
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

    if os.name == "nt" and not getattr(sys, "frozen", False):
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


def _run_bundle_verification(audio_path: str, report_path: str) -> int:
    """Kiểm thử nội bộ toàn bộ pipeline thật sau khi đóng gói .exe (chỉ chạy khi truyền cờ --verify-bundle)."""
    import queue
    import time
    from src.app_paths import app_path, get_app_dir, get_bundle_dir, resource_path
    from src.andamiro_brain import AndamiroBrainAdvisor
    from src.ddc_engine import DDCOnsetPredictor
    from src.genre_manager import load_rise_skill_dna
    from src.gui import GenerationJobConfig, PumpChartGenGUI
    from src.ml_step_placer import MLStepPlacer
    from src.pattern_selector import PatternSelector

    lines = []
    try:
        t0 = time.perf_counter()
        lines.append(f"frozen={getattr(sys, 'frozen', False)}")
        lines.append(f"bundle_dir={get_bundle_dir()}")
        lines.append(f"app_dir={get_app_dir()}")

        # 1. Verify all bundled resources exist and NO private API keys leaked inside bundle
        required_assets = [
            ("assets", "models", "ddc_onset_net.pt"),
            ("assets", "models", "andamiro_brain.pt"),
            ("assets", "models", "step_placer_micro.pt"),
            ("assets", "models", "step_placer_multi.pt"),
            ("assets", "config", "level_profiles.json"),
            ("assets", "config", "run_rules.json"),
            ("assets", "config", "foot_transition_matrix.json"),
            ("assets", "config", "piu_rise_skill_dna.json"),
            ("assets", "config", "piu_bpm_band_dna.json"),
            ("assets", "config", "piu_singles_knowledge.json"),
            ("assets", "patterns"),
        ]
        for parts in required_assets:
            p = resource_path(*parts)
            assert os.path.exists(p), f"Missing bundled asset: {p}"
        for secret in ("ai_keys.json", "gemini_key.json"):
            sp = os.path.join(get_bundle_dir(), "assets", "config", secret)
            assert not os.path.exists(sp), f"SECURITY LEAK: {sp} must NOT be bundled!"
        lines.append("assets_check=OK (0 secrets leaked)")

        # 2. Load models & DNA & pattern library
        ddc_pred = DDCOnsetPredictor()
        assert ddc_pred.is_ready, "DDCOnsetPredictor failed to load"
        brain = AndamiroBrainAdvisor()
        ml = MLStepPlacer()
        dna = load_rise_skill_dna()
        assert len(dna.get("skills", {})) >= 4, "RISE DNA missing"
        selector = PatternSelector(resource_path("assets", "patterns"))
        assert len(selector.loaded_patterns) > 50, "Patterns failed to load"
        lines.append(
            f"models_loaded=OK (ddc={ddc_pred.is_ready}, brain={brain.is_ready}, "
            f"ml={ml.net is not None}, patterns={len(selector.loaded_patterns)})"
        )

        # 3. Run the EXACT production GUI pipeline (DDC default S16 + Standard Gimmick + SSC + Preview)
        fake_gui = object.__new__(PumpChartGenGUI)
        fake_gui.msg_queue = queue.Queue()
        cfg = GenerationJobConfig(
            audio_path=audio_path,
            title="VerifyBundle",
            artist="Test",
            step_artist="GreatMan",
            difficulty="S16",
            intro_skip_beats=4.0,
            target_bpm=150.0,
            auto_detect_bpm=True,
            manual_offset_str="",
            auto_align_offset=True,
            open_output_folder=False,
            use_gimmicks=True,
            gimmick_level="STANDARD",
            beat_sync_mode="DDC",
            skill_focus="MIX",
        )
        fake_gui.run_pipeline(cfg)

        errors = []
        info_msgs = []
        preview_ready = ""
        while not fake_gui.msg_queue.empty():
            kind, payload = fake_gui.msg_queue.get_nowait()
            if kind == "error":
                errors.append(str(payload))
            elif kind == "info":
                info_msgs.append(str(payload[1]) if isinstance(payload, tuple) else str(payload))
            elif kind == "preview_ready":
                preview_ready = str(payload)

        assert not errors, f"Pipeline reported errors: {errors}"
        out_ssc = app_path("output", "VerifyBundle_S16_DDC", "VerifyBundle.ssc")
        out_mp3 = app_path("output", "VerifyBundle_S16_DDC", "VerifyBundle.mp3")
        assert os.path.isfile(out_ssc) and os.path.getsize(out_ssc) > 1000, f"Missing SSC: {out_ssc}"
        assert os.path.isfile(out_mp3) and os.path.getsize(out_mp3) > 1000, f"Missing MP3: {out_mp3}"
        assert preview_ready and os.path.isfile(preview_ready), f"Missing preview: {preview_ready}"

        dt = time.perf_counter() - t0
        lines.append(
            f"pipeline=OK | elapsed={dt:.2f}s | ssc_bytes={os.path.getsize(out_ssc)} | "
            f"mp3_bytes={os.path.getsize(out_mp3)} | preview=OK"
        )
        if info_msgs:
            lines.append("summary=" + info_msgs[-1].replace("\n", " // "))
        lines.append("RESULT=PASS")
        rc = 0
    except Exception:
        lines.append("RESULT=FAIL")
        lines.append(traceback.format_exc())
        rc = 1

    os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return rc


def main():
    multiprocessing.freeze_support()
    _configure_windows_console()

    if len(sys.argv) >= 4 and sys.argv[1] == "--verify-bundle":
        sys.exit(_run_bundle_verification(sys.argv[2], sys.argv[3]))

    try:
        from src.gui import PumpChartGenGUI

        root = tk.Tk()
        app = PumpChartGenGUI(root)
        if len(sys.argv) >= 2 and sys.argv[1] == "--verify-gui":
            root.update_idletasks()
            root.update()
            root.after(400, root.destroy)
        root.mainloop()
    except Exception:
        err_txt = traceback.format_exc()
        try:
            from src.app_paths import app_path
            with open(app_path("error_traceback.log"), "w", encoding="utf-8") as fh:
                fh.write(err_txt)
        except Exception:
            pass
        if "--verify-gui" not in sys.argv:
            try:
                from tkinter import messagebox
                r = tk.Tk()
                r.withdraw()
                messagebox.showerror("Auto Generate Chart PIU - Error", err_txt[:1500])
                r.destroy()
            except Exception:
                pass
        raise


if __name__ == "__main__":
    main()
