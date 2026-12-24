# PyInstaller build of the windowed viewer (run by build.ps1).
#
# steplib (step21) and step21-render are taken from this repository's source,
# never from a package index: PyPI may have an unrelated "steplib".
# ISO's docs/short-names.txt and docs/mim_lf.exp are deliberately not
# included (ISO licence); install.ps1 copies the user's own copies.
from pathlib import Path

from PyInstaller.utils.hooks import collect_dynamic_libs

here = Path(SPECPATH)
renderer = here.parents[1]
source = [str(renderer.parent / "src"), str(renderer / "src")]

a = Analysis(
    [str(here / "launch.py")],
    pathex=source,
    binaries=collect_dynamic_libs("glfw"),
    hiddenimports=[
        "glcontext",
        "step21_render.render",
        "step21_render.viewer",
        "step21_render.gui.gl",
        "step21_render.points",
        "step21_render.material",  # imported inside a function by points
        "step21_render.validity",
    ],
    excludes=["tkinter", "pytest", "hypothesis", "mypy", "setuptools"],
)
for name, path, _ in a.pure:
    if name.split(".")[0] in ("step21", "step21_render"):
        if not any(Path(path).is_relative_to(s) for s in source):
            raise SystemExit(f"{name} is not this repository's: {path}")
exe = EXE(
    PYZ(a.pure),
    a.scripts,
    exclude_binaries=True,
    name="step21-viewer",
    console=False,
    upx=False,
)
COLLECT(
    exe,
    a.binaries,
    a.datas,
    name="step21-viewer",
    upx=False,
)
