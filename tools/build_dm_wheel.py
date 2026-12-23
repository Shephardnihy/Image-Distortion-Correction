"""Build the Python 3.10 DigitalMicrograph wheel from a clean source snapshot."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import tomllib

ROOT = Path(__file__).resolve().parents[1]


def main():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    version = project["project"]["version"] + "+dm310"
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp)
        shutil.copytree(ROOT / "src", stage / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        # GMS supplies NumPy and passes frames directly as arrays.
        (stage / "pyproject.toml").write_text(f"""[project]
name = "{project['project']['name']}"
version = "{version}"
description = "STEM stack registration for Gatan DigitalMicrograph with Python 3.10"
requires-python = ">=3.10,<3.11"
dependencies = ["numpy>=1.23.5,<2", "scipy>=1.15,<1.16", "torch==2.8.0"]

[build-system]
requires = {project['build-system']['requires']}
build-backend = "{project['build-system']['build-backend']}"
""", encoding="utf-8")
        subprocess.run(["uv", "build", "--wheel", "--offline", "--out-dir", str(ROOT / "dist"),
                        str(stage)], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
