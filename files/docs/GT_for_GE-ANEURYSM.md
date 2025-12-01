### Creating ground thruth for the GE-ANEURYSM dataset

#### Generate ground truth paths for the baseline

```shell
python tools/generate_baseline_paths.py \
  --input-guidelines data/parsed_guidelines.txt \
  --prompt files/prompts/baseline_prompts/generate_baseline_paths.j2 \
  --output assets/baseline_paths/liver/liver.txt
  ```

#### Generating Ground Truth for the GE-ANEURYSM Dataset

```bash
python tools/synthesize_ground_truth.py \
  --filenames files/filenames/ANEURYSM/filenames.txt \
  --prompt files/prompts/internal_report_prompts/matching_paths_to_reports_ground_truth_synthesis.j2 \
  --decision-paths assets/baseline_paths/liver.txt \
  --output assets/synthetic_ground_truth/synthesized_ground_truth_liver.csv
  --organ liver
```

#### Script for Generating Ground Truth for the GE-ANEURYSM Dataset

```bash
./scripts/synthesized_gt_script.sh
```