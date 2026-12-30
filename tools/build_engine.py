"""Freeze the app into one folder without Python, for the desktop window: dist/engine/solar-load."""
import os
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    from PyInstaller.__main__ import run
    entry = root / "build" / "engine" / "solar_load.py"
    entry.parent.mkdir(parents=True, exist_ok=True)
    entry.write_text("import sys\nfrom surface_solar_load_statistics.app.server import main\nsys.exit(main())\n", encoding="utf-8")
    package = root / "src" / "surface_solar_load_statistics"
    data = [f"{package / a}{os.pathsep}surface_solar_load_statistics/{a}" for a in ("models", "app/web")]
    unused = ("tkinter", "matplotlib", "pandas", "scipy", "PIL", "IPython", "pytest", "pvlib")
    run(["--noconfirm", "--clean", "--onedir", "--console", "--name", "solar-load", "--distpath", str(root / "dist" / "engine"),
         "--workpath", str(entry.parent), "--specpath", str(entry.parent), "--paths", str(root / "src"),
         "--hidden-import", "certifi", "--collect-data", "certifi",
         *(x for d in data for x in ("--add-data", d)), *(x for u in unused for x in ("--exclude-module", u)), str(entry)])
    program = root / "dist" / "engine" / "solar-load" / ("solar-load.exe" if os.name == "nt" else "solar-load")
    if not program.is_file():
        raise SystemExit(f"Expected program was not made: {program}")
    print(program)


if __name__ == "__main__":
    sys.exit(main())
