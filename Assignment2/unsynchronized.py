from __future__ import annotations

import argparse
import csv
import heapq
import multiprocessing as mp
import math
import io
from collections import Counter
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



HEADER = ('image', 'status', 'candidate_pixels', 'compute_seconds',
          'total_seconds', 'dice_if_reference', 'error')


def init_worker(count, total, output, reference, n):
    global processed_count, total_compute_time, out, ref, size
    processed_count, total_compute_time = count, total
    out, ref, size = output, reference, n


def process_one(task):
    index, path = task
    start = perf_counter()
    compute_seconds = None
    try:
        image, display_rgb = read_image(path)
        compute_start = perf_counter()
        smooth, candidate, brain = find_candidate(image)
        mask = (dijkstra_mask(smooth, candidate, brain) if candidate is not None
                else np.zeros_like(image, dtype=bool))
        compute_seconds = perf_counter() - compute_start
        score = dice_score(mask, ref) if ref else ''
        stem = f'{index:05d}_{path.stem}' if size > 1 else path.stem
        save_result(display_rgb, mask, out, stem)
        if ref:
            save_reference_overlay(display_rgb, ref, out, stem)
        status = 'candidate' if mask.any() else 'no_candidate'
        print(f'[{index}/{size}] {path.name}: {status}; '
              f'compute {compute_seconds:.3f}s; total {perf_counter()-start:.3f}s', flush=True)
        row = (str(path), status, int(mask.sum()), f'{compute_seconds:.4f}',
               f'{perf_counter()-start:.4f}', score, '')
    except Exception as exc:
        print(f'[{index}/{size}] {path.name}: ERROR: {exc}', flush=True)
        row = (str(path), 'error', '', '', f'{perf_counter()-start:.4f}', '', str(exc))
    # Test 1: count completed attempts, including errors.
    processed_count.value += 1
    # Test 2: accumulate measured computation durations at full precision.
    if compute_seconds is not None:
        total_compute_time.value += compute_seconds
    # Test 3: concurrent append, no lock, ordinary CSV writer.
    write_error = None
    try:
        with (out / 'results.csv').open('a', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow(row)
    except OSError as exc:
        write_error = str(exc)
    return row, compute_seconds, write_error


def csv_record(row):
    # Match CSV serialization, including empty fields and numeric values.
    buffer = io.StringIO(newline='')
    csv.writer(buffer).writerow(row)
    buffer.seek(0)
    return tuple(next(csv.reader(buffer)))


def run(paths, output, reference, p, baseline):
    print(f'\n=== {p} PROCESS(ES) ===', flush=True)
    output.mkdir(parents=True, exist_ok=True)
    # Initialize exactly once; never truncate the file from workers.
    with (output / 'results.csv').open('w', newline='', encoding='utf-8-sig') as f:
        csv.writer(f).writerow(HEADER)
    ctx = mp.get_context('spawn')
    count = ctx.Value('i', 0, lock=False)
    total = ctx.Value('d', 0.0, lock=False)
    start = perf_counter()
    with ctx.Pool(p, initializer=init_worker,
                  initargs=(count, total, output, reference, len(paths))) as pool:
        returned = pool.map(process_one, enumerate(paths, 1), chunksize=1)
    elapsed = perf_counter() - start
    expected = Counter(csv_record(r) for r, _, _ in returned)
    observed = Counter()
    malformed = 0
    parse_error = None
    header_ok = False
    try:
        with (output / 'results.csv').open(newline='', encoding='utf-8-sig') as f:
            reader = csv.reader(f, strict=True)
            header_ok = tuple(next(reader, [])) == HEADER
            for row in reader:
                if len(row) != len(HEADER):
                    malformed += 1
                else:
                    observed[tuple(row)] += 1
    except (OSError, UnicodeError, csv.Error) as exc:
        parse_error = str(exc)
    missing_ids = set(r[0] for r in expected) - set(r[0] for r in observed)
    ids = Counter()
    for r, n in observed.items():
        ids[r[0]] += n
    duplicates = sum(max(0, n-1) for n in ids.values())
    missing = sum((expected - observed).values())
    unexpected = sum((observed - expected).values())
    write_errors = sum(e is not None for _, _, e in returned)
    actual_time = math.fsum(t for _, t, _ in returned if t is not None)
    difference = actual_time - total.value
    print(f'\n===== SUMMARY: {p} PROCESS(ES) =====')
    print(f'Images submitted: {len(paths)}')
    print(f'Successful images: {sum(r[1] != "error" for r, _, _ in returned)}')
    print(f'Test 1 | Actual completed: {len(returned)} | Shared: {count.value} | Lost updates: {len(returned)-count.value}')
    print(f'Test 2 | Actual compute sum: {actual_time:.9f} s | Shared: {total.value:.9f} s | Difference: {difference:.9f} s')
    print(f'Test 2 | Match (floating-point tolerance): {math.isclose(actual_time,total.value,rel_tol=1e-12,abs_tol=1e-9)}')
    print(f'Test 3 | Expected rows: {sum(expected.values())} | Parsed well-shaped rows: {sum(observed.values())}')
    print(f'Test 3 | Missing image IDs: {len(missing_ids)} | Missing exact rows: {missing} | Duplicate image rows: {duplicates}')
    print(f'Test 3 | Unexpected or altered rows: {unexpected} | Malformed rows: {malformed} | Write errors: {write_errors}')
    print(f'Test 3 | Header valid: {header_ok} | Parse error: {parse_error}')
    print(f'Test 3 | CSV integrity: {"PASS" if header_ok and not any((missing,unexpected,malformed,write_errors,parse_error)) else "FAIL"}')
    print(f'End-to-end processing time (before audit): {elapsed:.6f} s')
    print(f'Speedup vs sequential: {baseline/elapsed:.4f}x | Efficiency: {100*baseline/elapsed/p:.2f}%')
    print(f'Saved output to: {output.resolve()}')
    return p, elapsed, len(returned)-count.value, difference, missing, unexpected, malformed, write_errors


def main():
    parser = argparse.ArgumentParser(description='MRI multiprocessing: three unsynchronized resource tests')
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('task2_all'))
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--processes', type=int, nargs='+', default=[1,2,4,8])
    parser.add_argument('--baseline', type=float, default=386.0)
    args = parser.parse_args()
    if not args.input.exists() or (args.reference and args.input.is_dir()):
        parser.error('Invalid input or reference (reference requires a single image)')
    if any(p < 1 for p in args.processes) or args.baseline <= 0:
        parser.error('Processes and baseline must be positive')
    paths = ([args.input] if args.input.is_file() else sorted(
        p for p in args.input.rglob('*') if p.suffix.lower() in EXTENSIONS
        and not p.stem.lower().endswith('_mask')
        and args.output.resolve() not in p.resolve().parents))
    if not paths:
        parser.error('No image files were found')
    summary = [run(paths, args.output / f'race{p}', args.reference, p, args.baseline) for p in args.processes]
    print('\n=== ALL RUNS ===')
    print('Processes | Seconds | Lost count | Compute difference (s) | Missing exact rows | Unexpected rows | Malformed | Write errors')
    for p,t,c,d,m,u,b,w in summary:
        print(f'{p:9d} | {t:7.2f} | {c:10d} | {d:22.9f} | {m:18d} | {u:15d} | {b:9d} | {w}')


if __name__ == '__main__':
    mp.freeze_support()
    main()
