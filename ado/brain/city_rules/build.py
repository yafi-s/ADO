"""Build city_rules.dll next to rules.cpp with the Visual Studio 2022 x64 tools."""

import subprocess
from pathlib import Path


VCVARS64 = Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat")


def main():
    source_dir = Path(__file__).resolve().parent
    command = (
        f'call "{VCVARS64}" && '
        "cl /nologo /O2 /std:c++17 /EHsc /W4 /LD /Focity_rules.obj /Fecity_rules.dll rules.cpp "
        "/link /IMPLIB:city_rules.lib"
    )
    return subprocess.run(f'cmd.exe /d /s /c "{command}"', cwd=source_dir, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
