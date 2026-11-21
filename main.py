"""SWRC Fit desktop entry point."""
import argparse
import os
import sys
import traceback
import gc
import faulthandler
from pathlib import Path
from gui.runtime_paths import resource_directory, workspace_directory, prepare_workspace

_FAULT_STREAM = None


def shutdown_gui(app, window, report):
    """Dispose Qt widgets before the application and Python interpreter exit."""
    from PySide6.QtCore import QCoreApplication, QEvent
    from shiboken6 import isValid
    report("Shutdown: releasing window and deferred Qt objects")
    if window is not None and isValid(window):
        window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    gc.collect()
    report("Shutdown: destroying QApplication")
    app.shutdown()
    gc.collect()
    report("Shutdown: QApplication destroyed")


def main():
    global _FAULT_STREAM
    parser = argparse.ArgumentParser(description="SWRC Fit desktop")
    parser.add_argument("--demo", action="store_true", help="Load demonstration data")
    parser.add_argument("--self-test", action="store_true", help="Run a Qt integration smoke test")
    parser.add_argument("--self-test-log", type=Path, help="Write the integration test result to this file")
    args = parser.parse_args()
    source_root = Path(__file__).resolve().parent
    resources = resource_directory(source_root)
    workspace = workspace_directory(source_root)
    frozen = getattr(sys, "frozen", False)
    prepare_workspace(workspace)
    lifecycle_log = (args.self_test_log.with_name("lifecycle.log") if args.self_test_log
                     else workspace / "logs" / "lifecycle.log")
    def report(message):
        with lifecycle_log.open("a",encoding="utf-8") as log:
            log.write(message + "\n")
    if frozen:
        fault_path = (args.self_test_log.with_name("native_fault.log") if args.self_test_log
                      else workspace / "logs" / "native_fault.log")
        _FAULT_STREAM = fault_path.open("a", encoding="utf-8", buffering=1)
        faulthandler.enable(file=_FAULT_STREAM, all_threads=True)
    # A windowed PyInstaller executable has no standard I/O streams.
    if frozen and (sys.stdout is None or sys.stderr is None):
        stream = (workspace / "logs" / "application.log").open("a", encoding="utf-8", buffering=1)
        if sys.stdout is None: sys.stdout = stream
        if sys.stderr is None: sys.stderr = stream
    if args.self_test:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ.setdefault("QT_API", "pyside6")
    qt_stream = None
    qt_handler_installed = False
    try:
        if frozen and sys.platform == "win32":
            # Explicitly select the bundled Qt platform plugins rather than a
            # Qt installation belonging to Anaconda or another application.
            plugins = resources / "PySide6" / "plugins"
            platforms = plugins / "platforms"
            for name in ("qwindows.dll", "qoffscreen.dll"):
                if not (platforms / name).is_file():
                    raise FileNotFoundError(platforms / name)
            os.environ["QT_PLUGIN_PATH"] = str(plugins)
            os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(platforms)
            # The packaged smoke test exercises the same native Windows QPA
            # as the ordinary desktop application, rather than offscreen Qt.
            os.environ["QT_QPA_PLATFORM"] = "windows"
            os.environ["QT_API"] = "pyside6"
            if args.self_test:
                os.environ["QT_DEBUG_PLUGINS"] = "1"
            from PySide6.QtCore import qInstallMessageHandler
            qt_log = (args.self_test_log.with_name("qt_plugins.log") if args.self_test_log
                      else workspace / "logs" / "qt_plugins.log")
            qt_stream = qt_log.open("a", encoding="utf-8", buffering=1)
            qt_stream.write(f"\nPlatform directory: {platforms}\n")
            def qt_message(_mode, _context, message):
                qt_stream.write(str(message) + "\n")
                qt_stream.flush()
            qInstallMessageHandler(qt_message)
            qt_handler_installed = True
        elif not frozen:
            from utils.qt_runtime import prepare_qt_runtime
            prepare_qt_runtime()
        from PySide6.QtWidgets import QApplication
        from PySide6.QtGui import QIcon
        from gui.main_window import MainWindow
        report("Startup: creating QApplication")
        app = QApplication.instance() or QApplication([sys.argv[0]])
        report("Startup: Qt platform = " + app.platformName())
        # Never retain a Python callback into Qt during interpreter shutdown.
        if qt_handler_installed:
            qInstallMessageHandler(None)
            qt_handler_installed = False
            qt_stream.close()
            qt_stream = None
        os.environ.pop("QT_DEBUG_PLUGINS", None)
        app.setApplicationName("SWRC Fit")
        app.setApplicationVersion("0.1.0")
        # PNG is supported by Qt without an additional ICO image plugin.
        icon_path = resources / "resources" / "swrc_fit.png"
        if not icon_path.is_file():
            icon_path = resources / "resources" / "swrc_fit.ico"
        if icon_path.is_file():
            app_icon = QIcon(str(icon_path))
            if app_icon.pixmap(32, 32).isNull():
                raise RuntimeError(f"Unable to load application icon: {icon_path}")
            app.setWindowIcon(app_icon)
            del app_icon
        window = MainWindow(workspace, resource_root=resources)
        if args.self_test:
            from gui.main_window import smoke_test
            smoke_test(window, app)
            report("Self-test: functionality passed; starting shutdown")
            shutdown_gui(app, window, report)
            window = None
            app = None
            if args.self_test_log:
                args.self_test_log.write_text("PASS\nGUI integration and Qt shutdown passed.\n", encoding="utf-8")
            return 0
        if args.demo:
            window.load_demo()
        window.show()
        code = app.exec()
        shutdown_gui(app, window, report)
        window = None
        app = None
        return code
    except Exception:
        report = traceback.format_exc()
        if args.self_test_log:
            args.self_test_log.write_text("FAIL\n" + report, encoding="utf-8")
        if not frozen:
            raise
        with (workspace / "logs" / "startup_error.log").open("a", encoding="utf-8") as log:
            log.write(report+"\n")
        if not args.self_test and sys.platform == "win32":
            import ctypes
            ctypes.windll.user32.MessageBoxW(0, "启动失败，请检查日志：\n" + str(workspace / "logs" / "startup_error.log"), "SWRC Fit", 0x10)
        return 1
    finally:
        if qt_handler_installed:
            qInstallMessageHandler(None)
        if qt_stream is not None:
            qt_stream.close()


if __name__ == "__main__":
    sys.exit(main())
