"""Image loading and colour helpers."""
import numpy as np
import cv2
import io
import sys
from PIL import Image, ImageCms, ImageOps, UnidentifiedImageError


def load_rgba(path):
    """Return float32 RGBA array in [0,1], shape (H,W,4), and a flag for real transparency."""
    try:
        im = Image.open(path)
        im.load()
    except FileNotFoundError:
        sys.exit("%s: no such file" % path)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as e:
        sys.exit("%s: not a readable image (%s)" % (path, type(e).__name__))
    icc = im.info.get("icc_profile")
    im = ImageOps.exif_transpose(im)                      # phone photos are stored turned
    if im.mode.startswith("I") or im.mode == "F":         # 16-bit grey: convert() clips it to white
        v = np.asarray(im).astype(np.float64)
        top = 65535.0 if v.max() > 255 else 255.0 if v.max() > 1 or im.mode != "F" else 1.0
        im = Image.fromarray(np.clip(v / top * 255.0 + 0.5, 0, 255).astype(np.uint8))
        icc = None
    if icc and im.mode in ("RGB", "RGBA", "CMYK"):        # Display P3, Adobe RGB, press profiles -> sRGB
        try:
            al = im.getchannel("A") if im.mode == "RGBA" else None
            src = im.convert("RGB") if al else im
            im = ImageCms.profileToProfile(src, ImageCms.ImageCmsProfile(io.BytesIO(icc)),
                                           ImageCms.createProfile("sRGB"), renderingIntent=1, outputMode="RGB")
            if al:
                im.putalpha(al)
        except (ImageCms.PyCMSError, OSError, ValueError):
            pass                                          # broken profile: use the values as they are
    im = im.convert("RGBA")
    a = np.asarray(im).astype(np.float32) / 255.0
    has_alpha = bool((a[..., 3] < 0.99).any())
    return a, has_alpha


def composite(rgba, bg=(1.0, 1.0, 1.0)):
    """Composite RGBA over a solid background -> RGB float32."""
    rgb = rgba[..., :3]
    al = rgba[..., 3:4]
    bg = np.asarray(bg, np.float32).reshape(1, 1, 3)
    return rgb * al + bg * (1 - al)


def rgb_to_lab(rgb):
    """float32 RGB [0,1] (...,3) -> Lab (L 0..100)."""
    shp = rgb.shape
    x = np.ascontiguousarray(rgb.reshape(-1, 1, 3).astype(np.float32))
    lab = cv2.cvtColor(x, cv2.COLOR_RGB2LAB)
    return lab.reshape(shp)


def lab_to_rgb(lab):
    shp = lab.shape
    x = np.ascontiguousarray(lab.reshape(-1, 1, 3).astype(np.float32))
    rgb = cv2.cvtColor(x, cv2.COLOR_LAB2RGB)
    return np.clip(rgb.reshape(shp), 0, 1)


def to_hex(rgb):
    r, g, b = [int(round(float(v) * 255)) for v in rgb]
    return "#%02X%02X%02X" % (max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b)))
