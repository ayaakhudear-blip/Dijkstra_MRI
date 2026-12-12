"""Run the Stage 3 experiments from the extracted project folder."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys
from time import strftime
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent

def run(script, folder, *args):
    subprocess.run([sys.executable, ROOT / "Stage3" / script, *map(str, args)],
                   cwd=folder, check=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "kaggle_3m")
    parser.add_argument("--sizes", type=int, nargs="+", default=[100, 500, 1000])
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if not args.input.is_dir():
        parser.error("Place kaggle_3m next to run_stage3.py or specify --input PATH.")
    for values in (args.sizes, args.workers, [args.repeats]):
        if min(values)<1 or len(values)!=len(set(values)):
            parser.error("Use distinct positive sizes and workers, and positive repeats.")
    folder = ROOT / "Results" / strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True)
    run("prepare_samples.py", folder, "--input", args.input.resolve(), "--sizes", *args.sizes)
    issues = []
    for size in args.sizes:
        result = folder / str(size)
        run("benchmark.py", folder, "--input", folder / "samples" / str(size),
            "--output", result, "--workers", *args.workers, "--repeats", args.repeats)
        with (result / "runs.csv").open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                ok = all(v=="0" for k,v in row.items() if k.startswith("csv_") and k!="csv_integrity")
                if row["version"]!="sequential":
                    ok = ok and row["compute_match"]=="True" and row["csv_integrity"]=="PASS"
                    ok = ok and all(row[k]=="0" for k in ("lost_updates","status_mismatches","candidate_pixels_mismatches"))
                    ok = ok and all(row[k]==str(size) for k in ("identical_mask","identical_overlay","compared_result_rows","successful_images"))
                    ok = ok and all(v=="0" for k,v in row.items() if k.endswith(("_mask","_overlay")) and not k.startswith("identical_"))
                if not ok:
                    issues.append(f"Check {size} images, run {row['run']}, workers {row['workers']}")
    note = folder / "checks.txt"
    note.write_text("\n".join(issues) if issues else "PASS", encoding="utf-8")
    archive = folder / ("CHECK_REQUIRED.zip" if issues else "Stage3_All_Evidence.zip")
    with ZipFile(archive, "w", ZIP_DEFLATED) as bundle:
        bundle.write(note,note.name)
        for size in args.sizes:
            base = folder / str(size)
            for file in [base / "runs.csv",base / "summary.csv",base / "system.json",*sorted((base/"logs").glob("*.txt"))]:
                bundle.write(file,file.relative_to(folder))
    print(note.read_text(), archive)
    if issues:
        sys.exit(1)

if __name__=="__main__":
    main()
