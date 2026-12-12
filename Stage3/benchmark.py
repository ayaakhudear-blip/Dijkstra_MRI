"""Run the existing ARTI503 MRI implementations and collect benchmark evidence."""

import argparse
from collections import Counter
import csv
from datetime import datetime
from hashlib import sha256
from importlib.metadata import version
from itertools import product
import json
import os
from pathlib import Path
import platform
import re
from statistics import mean
import subprocess
import sys
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

from PIL import Image, ImageChops


SCRIPTS = {
    "sequential": Path("../Stage1/sequential.py"),
    "synchronized": Path("parallel.py"),
}


def machine_details():
    info = {
        "measured_at": datetime.now().astimezone().isoformat(),
        "platform": platform.platform(),
        "logical_processors_visible_to_python": os.cpu_count(),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("numpy", "scipy", "Pillow")},
    }
    if platform.system() == "Windows":
        command = (
            "$c = Get-CimInstance Win32_ComputerSystem; "
            "$p = @(Get-CimInstance Win32_Processor); "
            "$o = Get-CimInstance Win32_OperatingSystem; "
            "[pscustomobject]@{manufacturer=$c.Manufacturer; model=$c.Model; "
            "ram_bytes=$c.TotalPhysicalMemory; cpu=($p.Name -join ', '); "
            "physical_cores=($p.NumberOfCores | Measure-Object -Sum).Sum; "
            "logical_processors=$c.NumberOfLogicalProcessors; os=$o.Caption; "
            "os_build=$o.BuildNumber} | ConvertTo-Json -Compress"
        )
        try:
            output = subprocess.check_output(
                ["powershell.exe", "-NoProfile", "-Command", command],
                stderr=subprocess.STDOUT, text=True, timeout=30,
            )
            info.update(json.loads(output))
        except (OSError, subprocess.SubprocessError, ValueError):
            info["hardware_details"] = "Automatic lookup failed. Supply Task Manager and Windows system details."
    return info


def image_index(dataset):
    paths = sorted(p for p in dataset.rglob("*") if p.is_file()
                   and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".dcm"}
                   and not p.stem.lower().endswith("_mask"))
    return {
        str(path): f"{i:05d}_{path.stem}" if len(paths) > 1 else path.stem
        for i, path in enumerate(paths, 1)
    }


def read_results(folder, expected):
    rows = {}
    counts = Counter()
    with (folder / "results.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        if header[:3] not in (["image", "status", "candidate_pixels"],
                              ["image", "space", "candidate_pixels"]):
            raise ValueError(f"Unexpected results header in {folder}: {header}")
        while True:
            try:
                row = next(reader)
            except StopIteration:
                break
            except (csv.Error, UnicodeError):
                counts["malformed"] += 1
                break
            if len(row) != len(header):
                counts["malformed"] += 1
                continue
            image, status, pixels = row[:3]
            if image not in expected:
                counts["unexpected_ids"] += 1
                continue
            if image in rows:
                counts["duplicate_ids"] += 1
                continue
            rows[image] = (status, pixels)
        counts["missing_ids"] = len(expected.keys() - rows.keys())
        counts["reported_image_errors"] = sum(status == "error" for status, _ in rows.values())
    return rows, counts


def same_pixels(left, right, mode):
    with Image.open(left) as a, Image.open(right) as b:
        return a.size == b.size and ImageChops.difference(a.convert(mode), b.convert(mode)).getbbox() is None


def compare_outputs(baseline, current, expected, reference_rows, rows):
    checks = Counter()
    for label, suffix, mode in (("mask", "mask", "L"), ("overlay", "overlay", "RGB")):
        names = {f"{stem}_{suffix}.png" for stem in expected.values()}
        for folder, side in ((baseline, "baseline"), (current, "parallel")):
            checks[f"{side}_unexpected_{label}"] = len(
                {p.name for p in folder.glob(f"*_{suffix}.png")} - names
            )
        for name in sorted(names):
            left, right = baseline / name, current / name
            if not left.is_file():
                checks[f"baseline_missing_{label}"] += 1
            if not right.is_file():
                checks[f"parallel_missing_{label}"] += 1
            if left.is_file() and right.is_file():
                try:
                    result = "identical" if same_pixels(left, right, mode) else "mismatched"
                except OSError:
                    result = "unreadable"
                checks[f"{result}_{label}"] += 1
    common = reference_rows.keys() & rows.keys()
    checks["compared_result_rows"] = len(common)
    for key in common:
        checks["status_mismatches"] += reference_rows[key][0] != rows[key][0]
        checks["candidate_pixels_mismatches"] += reference_rows[key][1] != rows[key][1]
    return checks


def audit_log(log):
    patterns = {
        "lost_updates": r"Lost updates: (-?\d+)",
        "compute_match": r"Match \(floating-point tolerance\): (True|False)",
        "csv_integrity": r"CSV integrity: (PASS|FAIL)",
        "successful_images": r"Successful images: (\d+)",
    }
    content = log.read_text(encoding="utf-8", errors="replace")
    return {key: match.group(1) if (match := re.search(pattern, content)) else "Unavailable"
            for key, pattern in patterns.items()}


def run_script(script, dataset, output, log, workers):
    command = [sys.executable, "-u", str(script), "--input", str(dataset), "--output", str(output)]
    if workers:
        command.extend(("--processes", str(workers)))
    print(f"Running {log.stem}...", flush=True)
    with log.open("wb") as stream:
        stream.write((subprocess.list2cmdline(command) + "\n\n").encode("utf-8"))
        stream.flush()
        start = perf_counter()
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        elapsed = perf_counter() - start
        stream.write(f"\nStage 3 wall-clock time: {elapsed:.6f} s\n".encode())
    if result.returncode:
        raise SystemExit(f"{script.name} exited with code {result.returncode}. See {log}.")
    print(f"{log.stem}: {elapsed:.2f} s", flush=True)
    return elapsed


def write_csv(path, records):
    columns = list(dict.fromkeys(key for row in records for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("kaggle_3m"))
    parser.add_argument("--output", type=Path, default=Path("stage3_benchmark"))
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1 or min(args.workers) < 1 or len(set(args.workers)) != len(args.workers):
        parser.error("Use positive repeat and worker counts, with each worker count listed once.")
    root = Path(__file__).resolve().parent
    scripts = {label: root / name for label, name in SCRIPTS.items()}
    for script in scripts.values():
        if not script.is_file():
            parser.error(f"Missing source file: {script}")
    dataset, out = args.input.resolve(), args.output.resolve()
    if not dataset.is_dir() or out == dataset or dataset in out.parents:
        parser.error("Use a valid dataset folder and a new output path outside it.")
    expected = image_index(dataset)
    if not expected:
        parser.error("The dataset folder contains no eligible MRI images.")
    if out.exists():
        parser.error("The output path already exists. Choose a new --output folder.")
    logs = out / "logs"
    logs.mkdir(parents=True)
    metadata = {
        **machine_details(),
        "input_images": len(expected),
        "input_file_list_sha256": sha256(
            "\n".join(sorted(Path(path).relative_to(dataset).as_posix() for path in expected)).encode()
        ).hexdigest(),
        "source_sha256": {label: sha256(path.read_bytes()).hexdigest()
                          for label, path in scripts.items()},
        "repeats": args.repeats,
        "worker_counts": args.workers,
        "timing_scope": "Wall time from launching Python to process exit, including CSV writes, "
                        "program-internal audits and progress redirected to logs. "
                        "External output comparisons are outside the timed interval.",
    }
    (out / "system.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    configurations = [("sequential", 0), *product(("synchronized",), args.workers)]
    details = []
    for repeat in range(1, args.repeats + 1):
        for label, workers in configurations:
            key = f"run{repeat}_{label}" + (f"_p{workers}" if workers else "")
            target = out / "outputs" / key
            log = logs / f"{key}.txt"
            elapsed = run_script(scripts[label], dataset, target, log, workers)
            result_dir = target
            if workers:
                prefix = "sync"
                result_dir = target / f"{prefix}{workers}"
            rows, counts = read_results(result_dir, expected)
            record = {
                "run": repeat, "version": label, "workers": workers or "N/A",
                "wall_seconds": round(elapsed, 6), "log": log.name,
                **{f"csv_{name}": counts[name] for name in
                   ("missing_ids", "unexpected_ids", "duplicate_ids", "malformed", "reported_image_errors")},
            }
            if workers:
                record.update(audit_log(log))
                checks = compare_outputs(baseline, result_dir, expected, reference_rows, rows)
                for metric in ("status_mismatches", "candidate_pixels_mismatches", "compared_result_rows"):
                    record[metric] = checks[metric]
                for kind in ("mask", "overlay"):
                    for metric in ("identical", "mismatched", "unreadable", "baseline_missing",
                                   "parallel_missing", "baseline_unexpected", "parallel_unexpected"):
                        record[f"{metric}_{kind}"] = checks[f"{metric}_{kind}"]
            else:
                baseline, reference_rows = result_dir, rows
            details.append(record)
            write_csv(out / "runs.csv", details)

    averages = []
    sequential_time = mean(row["wall_seconds"] for row in details if row["version"] == "sequential")
    for label, workers in configurations:
        count = workers or "N/A"
        times = [row["wall_seconds"] for row in details
                 if row["version"] == label and row["workers"] == count]
        avg = mean(times)
        speedup = sequential_time / avg
        averages.append({
            "version": label, "workers": count, "runs": len(times), "mean_seconds": round(avg, 6),
            "min_seconds": min(times), "max_seconds": max(times),
            "speedup": round(speedup, 6) if workers else "",
            "efficiency_percent": round(100 * speedup / workers, 4) if workers else "",
        })
    write_csv(out / "summary.csv", averages)
    archive = out / "Stage3_Evidence.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
        for path in [out / "system.json", out / "runs.csv", out / "summary.csv", *sorted(logs.glob("*.txt"))]:
            bundle.write(path, path.relative_to(out))
    print(f"Evidence saved to {archive}")


if __name__ == "__main__":
    main()
