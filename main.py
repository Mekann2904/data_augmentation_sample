#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Image augmentation visualization (PIL + NumPy only).

Usage:
  python augment_visualize.py --in your_image.jpg --out grid.png
  python augment_visualize.py --out grid.png   # uses a synthetic demo image
"""

from PIL import Image, ImageDraw, ImageFont, ImageEnhance, ImageFilter
import numpy as np
import math
import argparse


def make_synthetic_base(size=320):
    w = h = size
    base = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(base)

    draw.rectangle([40, 40, 200, 200], outline="black", width=4, fill=(240, 200, 120))
    draw.ellipse([170, 140, 300, 270], outline="black", width=4, fill=(130, 200, 240))
    draw.line([30, 290, 290, 30], fill="black", width=4)
    draw.polygon([(60, 250), (110, 220), (160, 250), (110, 280)], outline="black", fill=(200, 140, 220))

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 28)
    except Exception:
        font = ImageFont.load_default()
    draw.text((60, 10), "DATA AUG", fill="black", font=font)
    return base


def rotate(img, angle=25):
    return img.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=(255, 255, 255))


def flip(img):
    return img.transpose(Image.FLIP_LEFT_RIGHT)


def crop(img, frac=0.8):
    w, h = img.size
    cw, ch = int(w * frac), int(h * frac)
    left = (w - cw) // 2
    top = (h - ch) // 2
    cropped = img.crop((left, top, left + cw, top + ch))
    return cropped.resize((w, h), resample=Image.BICUBIC)


def shift(img, dx=25, dy=-20):
    return img.transform(
        img.size,
        Image.AFFINE,
        (1, 0, dx, 0, 1, dy),
        resample=Image.BICUBIC,
        fillcolor=(255, 255, 255),
    )


def zoom(img, scale=1.2):
    w, h = img.size
    nw, nh = int(w / scale), int(h / scale)
    left = (w - nw) // 2
    top = (h - nh) // 2
    cropped = img.crop((left, top, left + nw, top + nh))
    return cropped.resize((w, h), resample=Image.BICUBIC)


def shear(img, shear_factor=0.25):
    w, h = img.size
    xshift = abs(shear_factor) * h
    new_w = int(w + xshift)
    if shear_factor > 0:
        matrix = (1, shear_factor, -xshift, 0, 1, 0)
    else:
        matrix = (1, shear_factor, 0, 0, 1, 0)
    sheared = img.transform((new_w, h), Image.AFFINE, matrix, resample=Image.BICUBIC, fillcolor=(255, 255, 255))
    left = (new_w - w) // 2
    return sheared.crop((left, 0, left + w, h))


def brightness(img, factor=1.4):
    return ImageEnhance.Brightness(img).enhance(factor)


def contrast(img, factor=1.6):
    return ImageEnhance.Contrast(img).enhance(factor)


def saturation(img, factor=1.8):
    return ImageEnhance.Color(img).enhance(factor)


def hue(img, delta_degrees=40):
    arr = np.array(img.convert("RGB"), dtype=np.uint8)
    arr_f = arr.astype(np.float32) / 255.0
    r, g, b = arr_f[..., 0], arr_f[..., 1], arr_f[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    diff = mx - mn

    h = np.zeros_like(mx)
    mask = diff != 0
    rmask = mask & (mx == r)
    gmask = mask & (mx == g)
    bmask = mask & (mx == b)
    h[rmask] = ((g[rmask] - b[rmask]) / diff[rmask]) % 6
    h[gmask] = ((b[gmask] - r[gmask]) / diff[gmask]) + 2
    h[bmask] = ((r[bmask] - g[bmask]) / diff[bmask]) + 4
    h = h / 6.0

    s = np.zeros_like(mx)
    s[mx != 0] = diff[mx != 0] / mx[mx != 0]
    v = mx

    h = (h + delta_degrees / 360.0) % 1.0

    i = np.floor(h * 6).astype(np.int32)
    f = h * 6 - i
    p = v * (1 - s)
    q = v * (1 - f * s)
    t = v * (1 - (1 - f) * s)

    i_mod = i % 6
    out = np.zeros_like(arr_f)
    conds = [
        (i_mod == 0, np.stack([v, t, p], axis=-1)),
        (i_mod == 1, np.stack([q, v, p], axis=-1)),
        (i_mod == 2, np.stack([p, v, t], axis=-1)),
        (i_mod == 3, np.stack([p, q, v], axis=-1)),
        (i_mod == 4, np.stack([t, p, v], axis=-1)),
        (i_mod == 5, np.stack([v, p, q], axis=-1)),
    ]
    for m, val in conds:
        out[m] = val[m]

    out_u8 = (np.clip(out, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(out_u8)


def noise(img, sigma=20):
    arr = np.array(img).astype(np.float32)
    n = np.random.normal(0, sigma, arr.shape).astype(np.float32)
    out = np.clip(arr + n, 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def gaussian_blur(img, radius=2.0):
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def build_grid(examples, cols=4, thumb=240, pad=18, label_h=42):
    rows = math.ceil(len(examples) / cols)
    grid_w = cols * (thumb + pad) + pad
    grid_h = rows * (thumb + label_h + pad) + pad
    grid = Image.new("RGB", (grid_w, grid_h), "white")
    gdraw = ImageDraw.Draw(grid)

    try:
        lab_font = ImageFont.truetype("DejaVuSans.ttf", 20)
    except Exception:
        lab_font = ImageFont.load_default()

    for idx, (name, img) in enumerate(examples):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (thumb + pad)
        y0 = pad + r * (thumb + label_h + pad)

        gdraw.text((x0, y0), name, fill="black", font=lab_font)
        im = img.resize((thumb, thumb), resample=Image.BICUBIC)
        grid.paste(im, (x0, y0 + label_h))
    return grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", default=None, help="input image path (optional)")
    ap.add_argument("--out", dest="out_path", default="grid.png", help="output grid png path")
    args = ap.parse_args()

    if args.in_path:
        base = Image.open(args.in_path).convert("RGB")
    else:
        base = make_synthetic_base(320)

    examples = [
        ("Original", base),
        ("Rotation", rotate(base, 25)),
        ("Flip", flip(base)),
        ("Crop", crop(base, 0.78)),
        ("Shift", shift(base, 28, -22)),
        ("Zoom", zoom(base, 1.25)),
        ("Shear", shear(base, 0.25)),
        ("Brightness", brightness(base, 1.45)),
        ("Contrast", contrast(base, 1.7)),
        ("Saturation", saturation(base, 1.9)),
        ("Hue", hue(base, 45)),
        ("Noise", noise(base, 18)),
        ("Gaussian Blur", gaussian_blur(base, 2.2)),
    ]

    grid = build_grid(examples, cols=4)
    grid.save(args.out_path, format="PNG")
    print(f"Saved: {args.out_path}")


if __name__ == "__main__":
    main()
