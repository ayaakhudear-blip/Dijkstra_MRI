from __future__ import annotations

import argparse
import csv
import heapq
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".dcm"}


def read_image(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return a normalized grayscale image for segmentation and original-color view."""
    if path.suffix.lower() == ".dcm":
        import pydicom

        ds = pydicom.dcmread(path)
        array = ds.pixel_array.astype(np.float32)
        array = array * float(getattr(ds, "RescaleSlope", 1)) + float(
            getattr(ds, "RescaleIntercept", 0)
        )
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            array = array.max() + array.min() - array
        grayscale = array
    else:
        with Image.open(path) as source:
            display_rgb = np.asarray(source.convert("RGB"), dtype=np.uint8)
            grayscale = np.asarray(source.convert("L"), dtype=np.float32)
    if grayscale.ndim != 2:
        raise ValueError("Expected one 2D grayscale MRI slice")
    if min(grayscale.shape) < 64:
        raise ValueError("Image is too small (minimum 64 pixels per side)")
    finite = grayscale[np.isfinite(grayscale)]
    if not finite.size or finite.max() == finite.min():
        raise ValueError("The image has no usable contrast")
    grayscale = np.nan_to_num(grayscale, nan=float(finite.min()), posinf=float(finite.max()),
                              neginf=float(finite.min()))
    lo, hi = np.percentile(grayscale, [1, 99.5])
    if hi <= lo:
        lo, hi = grayscale.min(), grayscale.max()
    normalized = np.clip((grayscale - lo) / (hi - lo), 0, 1).astype(np.float32)
    if path.suffix.lower() == ".dcm":
        display = np.repeat((normalized * 255).astype(np.uint8)[..., None], 3, axis=2)
    else:
        display = display_rgb
    return normalized, display


def largest_component(mask: np.ndarray) -> np.ndarray:
    labels, count = ndi.label(mask)
    if not count:
        return np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == sizes.argmax()


def find_candidate(image: np.ndarray):
    smooth = ndi.gaussian_filter(image, 1.25)
    nonzero = smooth[smooth > 0.04]
    if nonzero.size < 1000:
        return smooth, None, None
    brain = largest_component(smooth > max(0.06, np.percentile(nonzero, 12)))
    brain = ndi.binary_fill_holes(brain)
    interior = ndi.binary_erosion(brain, iterations=6)
    if interior.sum() < 1000:
        return smooth, None, brain

    threshold = max(float(np.percentile(smooth[interior], 94)), 0.36)
    labels, count = ndi.label((smooth >= threshold) & interior)
    best = None
    best_score = 0.055
    h, w = image.shape
    for label in range(1, count + 1):
        region = labels == label
        size = int(region.sum())
        if size < max(16, int(interior.sum() * 0.0004)) or size > interior.sum() * 0.17:
            continue
        ring = ndi.binary_dilation(region, iterations=8) & interior & ~region
        if ring.sum() < 20:
            continue
        contrast = float(np.median(smooth[region]) - np.median(smooth[ring]))
        cy, cx = ndi.center_of_mass(region)
        centrality = 1 - 0.2 * (abs(cx / w - 0.5) + abs(cy / h - 0.5))
        score = contrast * centrality * min(1.3, np.sqrt(size / 60))
        if score > best_score:
            best, best_score = region, score
    return smooth, best, brain


def dijkstra_mask(smooth: np.ndarray, candidate: np.ndarray,
                  brain: np.ndarray) -> np.ndarray:
    """Two-label seeded shortest-path classification on a local pixel grid."""
    ys, xs = np.where(candidate)
    h, w = smooth.shape
    pad = max(20, round(2.5 * np.sqrt(len(ys))))
    y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + pad + 1)
    img = smooth[y0:y1, x0:x1]
    bright = candidate[y0:y1, x0:x1]
    allowed = brain[y0:y1, x0:x1]
    height, width = img.shape

    # Keep reliable bright pixels as foreground; the enclosing rim is background.
    core = ndi.binary_erosion(bright, iterations=2)
    if not core.any():
        core = bright
    background = allowed & ~ndi.binary_dilation(bright, iterations=10)
    if not background.any():
        raise ValueError("The candidate lacks surrounding brain pixels")
    fg_mean = float(np.median(img[core]))
    bg_mean = float(np.median(img[background]))
    fg_scale = max(0.08, float(np.std(img[core])))
    bg_scale = max(0.08, float(np.std(img[background])))
    dist = np.full((height, width), np.inf, dtype=np.float64)
    labels = np.zeros((height, width), dtype=np.uint8)
    heap = []
    for y, x in np.argwhere(core):
        dist[y, x], labels[y, x] = 0, 1
        heap.append((0.0, int(y), int(x), 1))
    # Sample the background so heap initialization stays manageable.
    for y, x in np.argwhere(background)[::3]:
        if labels[y, x] == 0:
            dist[y, x], labels[y, x] = 0, 2
            heap.append((0.0, int(y), int(x), 2))
    heapq.heapify(heap)
    neighbors = ((-1, 0), (1, 0), (0, -1), (0, 1))
    while heap:
        cost, y, x, label = heapq.heappop(heap)
        if cost > dist[y, x] + 1e-10 or label != labels[y, x]:
            continue
        for dy, dx in neighbors:
            ny, nx = y + dy, x + dx
            if not (0 <= ny < height and 0 <= nx < width and allowed[ny, nx]):
                continue
            intensity = float(img[ny, nx])
            center = fg_mean if label == 1 else bg_mean
            scale = fg_scale if label == 1 else bg_scale
            edge = 1.0 + 7 * abs(float(img[y, x]) - intensity)
            appearance = 2.0 * min(4, ((intensity - center) / scale) ** 2)
            new_cost = cost + edge + appearance
            if new_cost + 1e-10 < dist[ny, nx]:
                dist[ny, nx], labels[ny, nx] = new_cost, label
                heapq.heappush(heap, (new_cost, ny, nx, label))
    local = (labels == 1) & allowed
    local = largest_component(local)
    local = ndi.binary_fill_holes(local)
    local = ndi.binary_opening(local, iterations=1)
    result = np.zeros((h, w), dtype=bool)
    result[y0:y1, x0:x1] = local
    return result


def save_result(display_rgb: np.ndarray, mask: np.ndarray, output: Path, stem: str):
    output.mkdir(parents=True, exist_ok=True)
    overlay = display_rgb.copy()
    boundary = mask & ~ndi.binary_erosion(mask, iterations=2)
    overlay[boundary] = [255, 40, 40]
    Image.fromarray(overlay).save(output / f"{stem}_overlay.png")
    Image.fromarray((mask * 255).astype(np.uint8)).save(output / f"{stem}_mask.png")


def save_reference_overlay(display_rgb: np.ndarray, reference: Path,
                           output: Path, stem: str):
    """Write a separate overlay for a supplied ground-truth mask (if available)."""
    ref = np.asarray(Image.open(reference).convert("L")) > 127
    if ref.shape != display_rgb.shape[:2]:
        raise ValueError("Reference mask dimensions do not match the MRI")
    overlay = display_rgb.copy()
    boundary = ref & ~ndi.binary_erosion(ref, iterations=2)
    overlay[boundary] = [40, 255, 80]
    Image.fromarray(overlay).save(output / f"{stem}_reference_overlay.png")


def dice_score(mask: np.ndarray, path: Path) -> float:
    ref = np.asarray(Image.open(path).convert("L")) > 127
    if ref.shape != mask.shape:
        raise ValueError("Reference mask dimensions do not match the MRI")
    denominator = int(mask.sum()) + int(ref.sum())
    return 2 * int((mask & ref).sum()) / denominator if denominator else 1.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="One MRI slice or a folder")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--reference", type=Path, help="Optional reference mask for one slice")
    args = parser.parse_args()
    if not args.input.exists():
        parser.error(f"Input does not exist: {args.input}")
    if args.reference and args.input.is_dir():
        parser.error("--reference is supported only with a single input image")
    paths = ([args.input] if args.input.is_file() else
             sorted(p for p in args.input.rglob("*") if p.suffix.lower() in EXTENSIONS
                    and not p.stem.lower().endswith("_mask")
                    and args.output.resolve() not in p.resolve().parents))
    if not paths:
        parser.error("No image files were found")
    rows = []
    for index, path in enumerate(paths, 1):
        start = perf_counter()
        try:
            image, display_rgb = read_image(path)
            compute_start = perf_counter()
            smooth, candidate, brain = find_candidate(image)
            mask = (dijkstra_mask(smooth, candidate, brain) if candidate is not None
                    else np.zeros_like(image, dtype=bool))
            compute_seconds = perf_counter() - compute_start
            score = dice_score(mask, args.reference) if args.reference else ""
            # Avoid duplicate names when images in different folders share a stem.
            stem = f"{index:05d}_{path.stem}" if len(paths) > 1 else path.stem
            save_result(display_rgb, mask, args.output, stem)
            if args.reference:
                save_reference_overlay(display_rgb, args.reference, args.output, stem)
            status = "candidate" if mask.any() else "no_candidate"
            print(f"[{index}/{len(paths)}] {path.name}: {status}; "
                  f"compute {compute_seconds:.3f}s; total {perf_counter()-start:.3f}s",
                  flush=True)
            rows.append((str(path), status, int(mask.sum()), f"{compute_seconds:.4f}",
                         f"{perf_counter()-start:.4f}", score, ""))
        except Exception as exc:
            print(f"[{index}/{len(paths)}] {path.name}: ERROR: {exc}", flush=True)
            rows.append((str(path), "error", "", "", f"{perf_counter()-start:.4f}",
                         "", str(exc)))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "results.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(("image", "status", "candidate_pixels", "compute_seconds",
                         "total_seconds", "dice_if_reference", "error"))
        writer.writerows(rows)
    print(f"Saved output to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
