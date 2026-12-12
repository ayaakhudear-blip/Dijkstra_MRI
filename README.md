# ARTI503 | Dijkstra MRI image processing

## Group 3 · Windows PowerShell
Extract the ZIP. Open the folder containing run_stage3.py in VS Code. Place the original kaggle_3m directory next to that file. Use the same dataset, Python version and package versions on both CPU architectures. Keep the machine plugged in and close unrelated workloads.

    py -m pip install -r requirements.txt
    py run_stage3.py

The second command runs all three proposed sizes (100, 500, 1000 TIFF images). Each of three repeats runs the sequential baseline and synchronized multiprocessing at 1, 2, 4 and 8 processes. This gives 45 timed runs per machine. The one-process pool is measured separately from the sequential baseline. Prepare enough disk space for 24,000 mask and overlay pairs per machine. Each invocation creates a new timestamped Results folder.

Optional quick test before the full run

    py run_stage3.py --sizes 10 --workers 2 --repeats 1

Keep the quick test separate from reported experiments. To use an existing dataset elsewhere, append --input "D:\Data\kaggle_3m" to either command.

## Handoff
After PASS, send the full experiment's Results/<timestamp>/Stage3_All_Evidence.zip to Group 4. Label the copy by device. Each size has runs.csv, summary.csv, system.json and logs. Verify CPU details and compare input list hashes for matching sizes across devices. The hashes cover relative filenames only. If CHECK_REQUIRED.zip appears, inspect checks.txt, runs.csv and logs before using averages. Logs may include local paths. Share only within the team.

## Code map
- Stage1/sequential.py is the original baseline and is called directly by Stage 3. Keep the full folder structure.
- Assignment2 contains both historical parallel variants for discussion. Their default timing reference belongs to the earlier assignment. Keep historical measurements separately.
- Stage3/prepare_samples.py creates nested samples using seed 503 and excludes reference masks.
- Stage3/parallel.py distributes whole images across processes. A lock protects aggregate counters. The parent writes the CSV.
- Stage3/benchmark.py measures process wall time including startup, file operations and internal checks. External comparisons are excluded. Speedup uses the measured mean sequential time for the same input. Efficiency is speedup divided by process count, expressed as a percentage.
- run_stage3.py coordinates sampling, timing, validation and evidence packaging. Output agreement checks implementation consistency only.

## Dataset
- This project uses the Brain MRI Segmentation (LGG) dataset by Mateusz Buda, available on Kaggle.
https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation
- After downloading, extract the dataset and place the kaggle_3m folder in the project root directory, alongside run_stage3.py.
