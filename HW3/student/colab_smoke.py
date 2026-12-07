"""Colab entry point for the HW3 smoke test: mounts Google Drive if needed, then runs colab_smoke.sh.

Run it with %run in a notebook cell, not !python: drive.mount() needs the notebook kernel.
    %run HW3/student/colab_smoke.py [MODEL_DIR]
Arguments go to colab_smoke.sh; set AGENT / LIMIT / LIMIT_TOOL with %env.
"""
import os
import subprocess
import sys

from google.colab import drive

if not os.path.isdir("/content/drive/MyDrive"):
    drive.mount("/content/drive")

script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "colab_smoke.sh")
# A child process's stdout does not reach the notebook cell, so relay it line by line.
proc = subprocess.Popen(["bash", script, *sys.argv[1:]], stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in proc.stdout:
    print(line, end="", flush=True)
if proc.wait():
    raise SystemExit(f"colab_smoke.sh failed with exit code {proc.returncode}")
