"""Jarlic's brand assets from docs/jarlic/jarlic-logo.png and jarlic.gif (Pillow):

  chat/assets/logo.bin        PIMG: the 64x64 and 168x168 logo (ui.c images_load)
  chat/assets/splash.bin      PSPL: the gif's frames (RGBA, u16 w,h, u16 n, u16 ms a frame) -- draw_loading plays
                              them once, then shows the logo
  chat/sce_sys/icon0.png      512x512 home-screen icon
  chat/sce_sys/pic1.png       1920x1080 launch picture (dark, the logo centred)
"""
from PIL import Image
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "docs" / "jarlic"
OUT = ROOT / "chat" / "assets"
SYS = ROOT / "chat" / "sce_sys"

def pimg(sizes):
    logo = Image.open(D / "jarlic-logo.png").convert("RGBA")
    blobs = [logo.resize((s, s), Image.LANCZOS).tobytes() for s in sizes]
    off = 8 + 8 * len(sizes)
    hdr = b"PIMG" + struct.pack("<I", len(sizes))
    body = b""
    for s, b in zip(sizes, blobs):
        hdr += struct.pack("<HHI", s, s, off + len(body)); body += b
    (OUT / "logo.bin").write_bytes(hdr + body)
    print("logo.bin", len(hdr) + len(body))

def splash():
    im = Image.open(D / "jarlic.gif")
    n = getattr(im, "n_frames", 1)
    dur = int(im.info.get("duration", 100))
    frames = []
    import numpy as np
    for i in range(n):
        im.seek(i)
        a = np.asarray(im.convert("RGB")).astype(np.int16)
        alpha = np.where(a.min(axis=2) > 236, 0, 255).astype(np.uint8)   # the near-white background -> transparent
        frames.append(np.dstack([a.astype(np.uint8), alpha]).tobytes())
    w, h = im.size
    out = b"PSPL" + struct.pack("<HHHH", w, h, n, dur) + b"".join(frames)
    (OUT / "splash.bin").write_bytes(out)
    print("splash.bin", len(out), w, h, n, dur)

def sys():
    logo = Image.open(D / "jarlic-logo.png").convert("RGBA")
    bg = Image.new("RGB", (512, 512), (11, 28, 58)); bg.paste(logo.resize((512, 512), Image.LANCZOS), (0, 0), logo.resize((512, 512), Image.LANCZOS))
    bg.save(SYS / "icon0.png")
    p1 = Image.new("RGB", (1920, 1080), (11, 28, 58))
    s = logo.resize((760, 760), Image.LANCZOS); p1.paste(s, ((1920 - 760) // 2, (1080 - 760) // 2), s)
    p1.save(SYS / "pic1.png")
    print("icon0.png, pic1.png")

if __name__ == "__main__":
    pimg((64, 168)); splash(); sys()
