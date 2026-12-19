"""Build an isolated, tested Windows onedir release of SWRC Fit."""
import argparse
from datetime import datetime
from pathlib import Path
import shutil
import subprocess
import sys
import os
import struct
import importlib.util


VERSION = "0.2.0"
ROOT = Path(__file__).resolve().parent

QT_PLATFORM_NAMES = ("qwindows.dll", "qoffscreen.dll")
QT_PLATFORM_DEST = "PySide6/plugins/platforms"


def find_qt_platforms():
    spec = importlib.util.find_spec("PySide6")
    if spec is None or spec.origin is None:
        raise RuntimeError("PySide6 is not installed in the build interpreter")
    package = Path(spec.origin).resolve().parent
    candidates = [package / "plugins/platforms", package / "Qt/plugins/platforms"]
    candidates.extend(p.parent for p in package.rglob("qwindows.dll"))
    for directory in candidates:
        if all((directory / name).is_file() for name in QT_PLATFORM_NAMES):
            return directory
    raise FileNotFoundError(f"Missing Qt platform DLLs (qwindows.dll, qoffscreen.dll) in {package}")


def checked(command, cwd, log):
    print("\n>>> " + subprocess.list2cmdline([str(x) for x in command]),flush=True)
    with open(log,"a",encoding="utf-8") as stream:
        stream.write("\n>>> " + subprocess.list2cmdline([str(x) for x in command]) + "\n")
        with subprocess.Popen([str(x) for x in command],cwd=cwd,stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace",
                              env={**os.environ,"PYTHONIOENCODING":"utf-8"}) as process:
            for line in process.stdout:
                print(line,end="",flush=True); stream.write(line); stream.flush()
            if process.wait(): raise RuntimeError(f"Command failed. See {log}")


def main():
    parser=argparse.ArgumentParser(description="Build SWRC Fit Windows x64 folder release")
    parser.add_argument("--zip",action="store_true",help="Also create a portable ZIP after successful verification")
    args=parser.parse_args()
    if sys.platform != "win32":
        parser.error("Windows EXE must be built on Windows using the project's .venv.")
    if struct.calcsize("P") != 8:
        parser.error("This release requires a 64-bit Python environment.")
    required=("main.py","gui/main_window.py","gui/plot_dialog.py","gui/runtime_paths.py",
              "core/data_io.py","utils/qt_runtime.py","data/examples/demo_import.csv",
              "resources/swrc_fit.ico","resources/swrc_fit.png")
    for name in required:
        if not (ROOT/name).is_file(): raise FileNotFoundError(ROOT/name)
    stamp=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    release=ROOT.parent / "SWRC_Fit_release" / f"v{VERSION}_{stamp}"
    release.mkdir(parents=True,exist_ok=False)
    log=release/"build.log"
    work=release/"build"; work.mkdir()
    icon=ROOT/"resources"/"swrc_fit.ico"
    icon_png=ROOT/"resources"/"swrc_fit.png"
    py=sys.executable
    checked([py,"-m","PyInstaller","--version"],ROOT,log)
    checked([py,"-m","pytest","-q"],ROOT,log)
    source_log=release/"source_self_test.log"
    source_command=[py,"main.py","--self-test","--self-test-log",str(source_log)]
    print("\n>>> " + subprocess.list2cmdline(source_command),flush=True)
    with log.open("a",encoding="utf-8") as stream:
        stream.write("\n>>> " + subprocess.list2cmdline(source_command) + "\n"); stream.flush()
        subprocess.run(source_command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                       env={**os.environ,"PYTHONIOENCODING":"utf-8"},timeout=240,check=True)
    if not source_log.is_file() or not source_log.read_text(encoding="utf-8").startswith("PASS\n"):
        raise RuntimeError(f"Source GUI self-test did not pass; check {log} and {source_log}.")
    qt_platforms = find_qt_platforms()
    print("Qt platform plugins:", qt_platforms, flush=True)
    # Only the demonstration CSV and app icon are added as data; private data,
    # projects, outputs and the development environment are not copied.
    command=[py,"-m","PyInstaller","--name","SWRC_Fit","--onedir","--windowed","--noupx",
             "--distpath",release,"--workpath",work/"pyinstaller","--specpath",work,
             "--icon",icon,"--add-data",f"{ROOT / 'data/examples/demo_import.csv'}:data/examples",
             "--add-data",f"{icon}:resources","--add-data",f"{icon_png}:resources",
             "--hidden-import","openpyxl",
             "--hidden-import","matplotlib.backends.backend_qtagg","--hidden-import","PySide6.QtSvg"]
    for name in QT_PLATFORM_NAMES:
        command.extend(["--add-binary", f"{qt_platforms / name}:{QT_PLATFORM_DEST}"])
    for module in ("PyQt5","PyQt6","PySide2","IPython","pytest","tkinter"):
        command.extend(["--exclude-module",module])
    command.append("main.py")
    checked(command,ROOT,log)
    app=release/"SWRC_Fit"; exe=app/"SWRC_Fit.exe"
    if not exe.is_file() or not (app/"_internal").is_dir():
        raise RuntimeError(f"Incomplete release: {app}")
    for icon_name in ("swrc_fit.ico", "swrc_fit.png"):
        if not (app/"_internal"/"resources"/icon_name).is_file():
            raise RuntimeError(f"Missing bundled application icon: {icon_name}")
    bundled_plugins = app / "_internal" / QT_PLATFORM_DEST
    for name in QT_PLATFORM_NAMES:
        if not (bundled_plugins / name).is_file():
            raise RuntimeError(f"Missing bundled Qt plugin: {bundled_plugins / name}")
    print("Both Qt platform DLLs verified in bundle.",flush=True)
    frozen_log=release/"exe_self_test.log"
    # Use the packaged executable, not the source interpreter, for final smoke test.
    print("\nTesting packaged EXE…",flush=True)
    result=subprocess.run([str(exe),"--self-test","--self-test-log",str(frozen_log)],
                          cwd=release,timeout=240)
    print(f"EXE exit code: {result.returncode} (0x{result.returncode & 0xffffffff:08X})",flush=True)
    if result.returncode or not frozen_log.is_file() or not frozen_log.read_text(encoding="utf-8").startswith("PASS\n"):
        raise RuntimeError(f"EXE self-test did not pass; check {frozen_log}, lifecycle.log, native_fault.log and qt_plugins.log in {release}.")
    notice=("SWRC Fit v"+VERSION+"\n\n运行方式：双击 SWRC_Fit.exe。必须保留 _internal 文件夹。\n"
            "文件 → 打开工作目录，可访问个人数据、项目、输出及日志。\n"
            "默认工作目录：%LOCALAPPDATA%\\SWRC_Fit\n"
            "此版本为测试发布版；未进行代码签名。跨电脑使用前请验证。\n"
            "程序依赖 Python、PySide6/Qt、NumPy、SciPy、pandas、Matplotlib、openpyxl 等第三方库；"
            "公开分发前需核对第三方许可证及相应义务。\n")
    (app/"使用说明.txt").write_text(notice,encoding="utf-8-sig")
    if args.zip:
        package=shutil.make_archive(str(release/f"SWRC_Fit_v{VERSION}_Windows"),"zip",root_dir=release,base_dir="SWRC_Fit")
        print("Portable ZIP:",package)
    print("\nBUILD AND EXE SELF-TEST PASSED")
    print("EXE:",exe)
    print("Release folder:",app)
    print("Build log:",log)


if __name__=="__main__":
    main()
