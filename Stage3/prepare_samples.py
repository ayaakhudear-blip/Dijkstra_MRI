"""Copy nested, deterministic samples of TIFF slices for benchmarking."""
from pathlib import Path
import argparse
import shutil
from random import Random

parser = argparse.ArgumentParser()
parser.add_argument("--input", type=Path, required=True)
parser.add_argument("--sizes", type=int, nargs="+", required=True)
args = parser.parse_args()
root = args.input.resolve()
out = Path("samples").resolve()
if root == out or root in out.parents or out.exists():
    parser.error("Use a new samples folder outside the dataset. Move any earlier samples first.")
paths = sorted((p.relative_to(root) for p in root.rglob("*") if p.is_file()
                and p.suffix.lower() in (".tif", ".tiff") and not p.stem.lower().endswith("_mask")),
               key=lambda p: p.as_posix())
if min(args.sizes)<1 or max(args.sizes)>len(paths):
    parser.error(f"Choose sizes between 1 and {len(paths)}.")
Random(503).shuffle(paths)
for size in sorted(set(args.sizes)):
    for path in paths[:size]:
        dst = out / str(size) / path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / path, dst)
    print(f"Prepared {size} images in {out / str(size)}")
