"""Jarlic's brand assets from docs/brand/ (Pillow):

  chat/assets/logo.bin        PIMG, three images (ui.c images_load): the 64x64 favicon (the header's icon and the
                              notes' avatar), the jar icon 168 px tall (the empty chat page, the loading fallback) and
                              the "Jarlic LLM" wordmark 72 px tall (its place under the jar), all from the dark
                              transparent PNGs of docs/brand
  chat/assets/splash.bin      PSPL: the initializing gif's frames (RGBA, u16 w,h, u16 n, u16 ms a frame): played once
                              by draw_loading
  chat/assets/loading.bin     PSPL: the loading gif, looped by draw_loading until the model is ready
  chat/sce_sys/icon0.png      512x512 home-screen icon
  chat/sce_sys/pic1.png       1920x1080 launch picture (dark, the logo centred)   (--sys only: they change the pkg)

Run: python export_jarlic_brand.py [--sys]
"""
from PIL import Image
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parent.parent
B = ROOT / "docs" / "brand"
D = ROOT / "docs" / "jarlic"
OUT = ROOT / "chat" / "assets"
SYS = ROOT / "chat" / "sce_sys"


def cut(path):   # the artwork's content box (alpha > 24), RGBA
    im = Image.open(path).convert("RGBA")
    box = im.split()[3].point(lambda v: 255 if v > 24 else 0).getbbox()
    return im.crop(box) if box else im


def pimg():
    fav = cut(B / "icons" / "jarlic-favicon-dark.png").resize((64, 64), Image.LANCZOS)
    jar = cut(B / "icons" / "jarlic-icon-dark-transparent.png")
    jar = jar.resize((round(jar.width * 168 / jar.height), 168), Image.LANCZOS)
    word = cut(B / "wordmarks" / "jarlic-wordmark-dark-transparent.png")
    word = word.resize((round(word.width * 72 / word.height), 72), Image.LANCZOS)
    ims = [fav, jar, word]
    off = 8 + 8 * len(ims)
    hdr = b"PIMG" + struct.pack("<I", len(ims))
    body = b""
    for im in ims:
        hdr += struct.pack("<HHI", im.width, im.height, off + len(body))
        body += im.tobytes()
    (OUT / "logo.bin").write_bytes(hdr + body)
    print("logo.bin", len(hdr) + len(body), [(im.width, im.height) for im in ims])


def gif(name, path):
    im = Image.open(path)
    n = getattr(im, "n_frames", 1)
    dur = int(im.info.get("duration", 100))
    frames = []
    for i in range(n):
        im.seek(i)
        frames.append(im.convert("RGBA").tobytes())
    w, h = im.size
    out = b"PSPL" + struct.pack("<HHHH", w, h, n, dur) + b"".join(frames)
    (OUT / name).write_bytes(out)
    print(name, len(out), w, h, n, dur)


def sys_icons():
    llm = D / "jarlic-logo-llm.png"   # the square logo + the "Jarlic LLM" wordmark (white on transparent)
    logo = Image.open(llm if llm.exists() else D / "jarlic-logo.png").convert("RGBA")
    ic = logo.resize((512, 512), Image.LANCZOS)
    bg = Image.new("RGB", (512, 512), (11, 28, 58))
    bg.paste(ic, (0, 0), ic)
    bg.save(SYS / "icon0.png")
    p1 = Image.new("RGB", (1920, 1080), (11, 28, 58))
    s = logo.resize((820, 820), Image.LANCZOS)
    p1.paste(s, ((1920 - 820) // 2, (1080 - 820) // 2), s)
    p1.save(SYS / "pic1.png")
    print("icon0.png, pic1.png")


if __name__ == "__main__":
    pimg()
    gif("splash.bin", B / "loading" / "initialize-dark.gif")
    gif("loading.bin", B / "loading" / "loading-dark.gif")
    if "--sys" in sys.argv:
        sys_icons()
