"""Profile a YOLO dataset release: image sizes, object sizes, class balance.

Usage:
    python -I scripts/dataset-stats.py <release_dir> [<release_dir> ...]

Reads only; prints a compact report per release. Works for detect (5 columns)
and segment (polygon) labels.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def polygon_area(xs: np.ndarray, ys: np.ndarray) -> float:
    if len(xs) < 3:
        return 0.0
    return float(abs(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))) / 2.0)


def profile(release: Path) -> None:
    print(f"\n=== {release.parent.name}/dataset-v{release.name.replace('dataset-v', '')} ===")
    sizes: Counter = Counter()
    objects_per_image: list[int] = []
    px_areas: list[float] = []
    frac_areas: list[float] = []
    aspects: list[float] = []
    vertices: list[int] = []
    per_split: dict[str, dict] = {}

    for split in ("train", "val", "test"):
        image_dir = release / split / "images"
        label_dir = release / split / "labels"
        if not image_dir.is_dir():
            continue
        images = sorted(p for p in image_dir.iterdir() if p.is_file())
        n_obj = 0
        n_empty = 0
        for image_path in images:
            with Image.open(image_path) as im:
                w, h = im.size
            sizes[(w, h)] += 1
            label_path = label_dir / (image_path.stem + ".txt")
            rows = []
            if label_path.is_file():
                for line in label_path.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if len(parts) >= 7:
                        coords = np.array([float(v) for v in parts[1:]], dtype=np.float64)
                        xs = coords[0::2] * w
                        ys = coords[1::2] * h
                        area = polygon_area(xs, ys)
                        px_areas.append(area)
                        frac_areas.append(area / (w * h))
                        bw = float(xs.max() - xs.min())
                        bh = float(ys.max() - ys.min())
                        if bh > 0:
                            aspects.append(bw / bh)
                        vertices.append(len(xs))
                        rows.append(parts[0])
                    elif len(parts) == 5:
                        cx, cy, bw_n, bh_n = (float(v) for v in parts[1:])
                        bw, bh = bw_n * w, bh_n * h
                        area = bw * bh
                        px_areas.append(area)
                        frac_areas.append(area / (w * h))
                        if bh > 0:
                            aspects.append(bw / bh)
                        rows.append(parts[0])
            n_obj += len(rows)
            objects_per_image.append(len(rows))
            if not rows:
                n_empty += 1
        per_split[split] = {"images": len(images), "objects": n_obj, "empty": n_empty}

    for split, info in per_split.items():
        pct = 100.0 * info["empty"] / info["images"] if info["images"] else 0.0
        print(f"{split:5s} images={info['images']:5d} objects={info['objects']:5d} "
              f"empty={info['empty']:4d} ({pct:4.1f}%)")
    print(f"image sizes: " + ", ".join(f"{w}x{h}×{n}" for (w, h), n in sizes.most_common(5)))

    if px_areas:
        a = np.array(px_areas)
        f = np.array(frac_areas)
        side = np.sqrt(a)
        print(f"object side (px, sqrt of area): p5={np.percentile(side, 5):.0f} "
              f"p50={np.percentile(side, 50):.0f} p95={np.percentile(side, 95):.0f} "
              f"max={side.max():.0f}")
        print(f"object area fraction of image: p5={np.percentile(f, 5)*100:.2f}% "
              f"p50={np.percentile(f, 50)*100:.2f}% p95={np.percentile(f, 95)*100:.2f}%")
        small = int((side < 32).sum())
        print(f"COCO small objects (side<32px): {small}/{len(side)} ({100*small/len(side):.1f}%)")
        if vertices:
            print(f"mask vertices: p50={np.median(vertices):.0f} max={max(vertices)}")
        if aspects:
            print(f"bbox aspect w/h: p5={np.percentile(aspects, 5):.2f} "
                  f"p50={np.percentile(aspects, 50):.2f} p95={np.percentile(aspects, 95):.2f}")
    if objects_per_image:
        opi = np.array(objects_per_image)
        print(f"objects per image: mean={opi.mean():.1f} p50={np.median(opi):.0f} max={opi.max()}")


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    for arg in argv[1:]:
        release = Path(arg).resolve()
        if not release.is_dir():
            print(f"not a directory: {release}", file=sys.stderr)
            continue
        profile(release)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
