"""
Try the art generator safely. Nothing here touches the real docs/ or state.npz:
everything is written to the sandbox/ folder, which git ignores.

  python test_art.py          render 6 random trips into a contact sheet (fast)
  python test_art.py 12       render 12 instead
  python test_art.py full     do a complete daily run (chemistry + gallery page)
"""
import os
import shutil
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
SANDBOX = os.path.join(ROOT, "sandbox")
sys.path.insert(0, ROOT)
import simulate as sim  # noqa: E402


def preview(count):
    os.makedirs(SANDBOX, exist_ok=True)
    B = np.load(os.path.join(ROOT, "state.npz"))["B"].astype(np.float32)
    px, cols = 500, 3
    rows = -(-count // cols)
    sheet = Image.new("RGB", (cols * px, rows * px))
    for i in range(count):
        seed = int.from_bytes(os.urandom(4), "little")
        trip = sim.design_trip(np.random.default_rng(seed), seed)
        img = sim.render(B, trip, px=px)
        img.save(os.path.join(SANDBOX, f"trip-{seed}.jpg"), quality=92)
        sheet.paste(img, ((i % cols) * px, (i // cols) * px))
        print(f"{i + 1}/{count}  seed {seed}  {trip['lens']} / {trip['palette']}")
    path = os.path.join(SANDBOX, "contact-sheet.jpg")
    sheet.save(path, quality=90)
    print("Saved", path)
    os.startfile(path)


def full_run():
    run_dir = os.path.join(SANDBOX, "full-run")
    shutil.rmtree(run_dir, ignore_errors=True)
    shutil.copytree(os.path.join(ROOT, "docs"), os.path.join(run_dir, "docs"))
    shutil.copy(os.path.join(ROOT, "state.npz"), run_dir)
    os.chdir(run_dir)
    os.environ["FORCE"] = "1"      # skip the once-per-day guard when testing
    sim.main()
    page = os.path.join(run_dir, "docs", "index.html")
    print("Saved", page)
    os.startfile(page)


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "6"
    full_run() if arg == "full" else preview(int(arg))
