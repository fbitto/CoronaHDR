from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import subprocess
import os
import sys

os.chdir(Path(__file__).resolve().parent)
output = Path(sys.argv[1] if len(sys.argv) > 1 else "dist")
root = output/"CoronaHDR"
archive = Path("artifacts/portable.zip")
with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=3) as bundle:
    for file in root.rglob("*"):
        if file.is_file() and "__pycache__" not in file.parts and file != root/"CoronaHDR.exe":
            bundle.write(file, file.relative_to(root))
    if not {"runtime/python.exe", "runtime/Lib/site-packages/coronahdr/__init__.py"}.issubset(bundle.namelist()):
        raise RuntimeError("Run build-windows.ps1 before packaging")
subprocess.run([os.environ["WINDIR"] + r"\Microsoft.NET\Framework64\v4.0.30319\csc.exe",
    "/nologo", "/target:winexe", "/platform:x64", "/define:PORTABLE",
    "/reference:System.IO.Compression.dll", "/reference:System.IO.Compression.FileSystem.dll",
    f"/resource:{archive},bundle", f"/out:{output}/CoronaHDR.exe", "CoronaHDR.cs"], check=True)
