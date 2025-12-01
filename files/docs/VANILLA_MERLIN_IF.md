## Evaluating VANILLA MERLIN for Incidental Findings

#### Running the Merlin Baseline

```bash
python tools/merlin_baseline.py \
  --nii_file files/filenames/ANEURYSM/filenames_short.txt \
  --prompts_path assets/baseline_paths/liver.txt \
  --output_folder outputs/merlin_baseline
```

#### Get statistics for the GE-ANEURYSM dataset

```bash
python playground/get_stats.py \
  --results outputs/merlin_baseline/files_filenames_ANEURYSM_filenames_short_liver.txt.json \
  --gt_csv assets/synthetic_ground_truth/synthesized_ground_truth_liver.csv
```

#### Using bash and sbatch scripts:
To automate and manage the execution of various tasks, you can use bash and sbatch scripts. 

For example, to calculate the Merlin baseline, you can submit the job using sbatch:
```bash
mkdir -p logs
sbatch scripts/calc_merlin.sbatch
```

Without submitting the job, you can run the script directly:
```bash
./scripts/calc_merlin.sh
```