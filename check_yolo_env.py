"""
Diagnostico rapido para YOLO/Ultralytics/PyTorch en este proyecto.

Uso:
    python check_yolo_env.py
    py -3.10 check_yolo_env.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys


def print_section(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def run(cmd: list[str]) -> None:
    print(f"$ {' '.join(cmd)}")
    try:
        completed = subprocess.run(
            cmd,
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
        )
        print(completed.stdout.strip())
    except Exception as exc:
        print(f"ERROR ejecutando comando: {exc}")


def main() -> int:
    print_section("Python")
    print(sys.executable)
    print(sys.version)

    print_section("NVIDIA")
    if shutil.which("nvidia-smi"):
        run(["nvidia-smi"])
    else:
        print("nvidia-smi no esta en PATH")

    print_section("Paquetes")
    run([
        sys.executable,
        "-m",
        "pip",
        "list",
        "--format=freeze",
    ])

    print_section("Import torch")
    try:
        import torch

        print(f"torch.__version__      = {torch.__version__}")
        print(f"torch.version.cuda    = {torch.version.cuda}")
        print(f"torch.cuda available  = {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"cuda device           = {torch.cuda.get_device_name(0)}")
    except Exception as exc:
        print(f"ERROR importando torch: {type(exc).__name__}: {exc}")
        return 1

    print_section("Import ultralytics")
    try:
        import ultralytics
        from ultralytics import YOLO  # noqa: F401

        print(f"ultralytics.__version__ = {ultralytics.__version__}")
        print("YOLO import OK")
    except Exception as exc:
        print(f"ERROR importando ultralytics: {type(exc).__name__}: {exc}")
        return 1

    print_section("Resultado")
    print("Ambiente YOLO listo.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
