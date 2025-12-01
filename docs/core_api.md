---
layout: default
title: Core API Documentation
---

# Core API Overview

This document outlines the primary helper modules under `core/` that the planner/executor framework relies on. Functions and classes listed here are considered the stable interface for orchestrating imaging analytics, large-language-model tooling, and data utilities.

## Integrations Layer (`core/integrations/`)

### `mass_segmentation.py`

- `get_mass_segmentations(nifti_file, output="segmentation_output", reuse_existing_segmentation=False, organ="liver", existing_segmentation_path=None, verbose=True) -> dict`
  - Wraps TotalSegmentator to produce a segmentation volume for liver, kidney/renal, lung, gallbladder, pancreas (nnUNet task), or the full anatomy (`organ="total"`).
  - Returns a dictionary containing the NIfTI segmentation object, the selected label mask (`fdata`), and `voxel_spacing` metadata.
  - Handles caching by hashing the source path and re-using cached `.nii.gz` masks when `reuse_existing_segmentation=True`.
- `find_existing_nifty_files(directory) -> nib.Nifti1Image | None`
  - Recursively scans for the latest `.nii`/`.nii.gz` file in `directory` and loads it with nibabel. Used when resuming pipeline runs.

### `organ_slicing.py`

- `get_organ_segmentation(nifti_file, organ="liver", output="output_segmentation_directory") -> nib.Nifti1Image`
  - Produces an organ-focused intensity volume by masking the requested organs via TotalSegmentator (`roi_subset`).
  - Supported organs: liver, renal/kidney, gallbladder, and lung lobes.
  - Returns a new NIfTI image with voxel intensities restricted to the segmented region.

### `visual_question_answering/CTAbdomenVLM.py`

- `class CTAbdomenVLM`
  - Abstract base class for VLM-backed question answering over abdominal CT studies. Concrete subclasses must implement `load_model()` and `image_text_matching()`.
- `class MerlinCTAbdomenVLM(CTAbdomenVLM)`
  - Loads the Merlin VLM (`merlin.models.Merlin`) onto GPU if available.
  - `set_heyparams(batch_size, num_workers)` stores dataloader configuration.
  - `load_data(paths, labels) -> (merlin.DataLoader, list)` verifies file existence and builds Merlin-compatible samples.
  - `image_text_matching(nifti_image_paths, questions) -> list`
    - Streams batches through the Merlin model and reports cosine similarity scores per (scan, question) pair.
- `class FTMerlinCTAbdomenVLM(MerlinCTAbdomenVLM)`
  - Placeholder subclass for fine-tuned Merlin variants (inherits base behavior).

### `visual_question_answering/merlin_vlm.py`

- `class MerlinModel(merlin.models.Merlin)`
  - Extends Merlin to expose a higher-level `image_text_matching(scan_paths, questions)` helper, mirroring the logic in `MerlinCTAbdomenVLM` but operating directly on the model instance.
  - `load_data(paths, labels)` returns a Merlin `DataLoader` plus the serialized request list.
  - `image_text_matching(...)` produces similarity scores and, for each sample, annotates the most similar question as the provisional answer.

## Utilities Layer (`core/utils/`)

### `azure_openai_utils.py`

- `get_token() -> str`
  - Exchanges client credentials for an Azure AD token, then performs token exchange for the Azure OpenAI audience. Cached for 60 seconds.
- `class RateLimitedAzureChatOpenAI(AzureChatOpenAI)`
  - Drops in for LangChain chat models with automatic retry/backoff on `openai.RateLimitError`.
  - `_generate(messages, stop=None, **kwargs)` is wrapped with `tenacity` to back off exponentially up to five retries.
- `invoke_with_retry(llm, prompt, retries=3)`
  - Generic retry helper that calls `llm.invoke(prompt)` and unwraps the `.content` when present.



### `hu_calibration.py`

- `calibrate_hu_scaling(nifti_path, air_roi=None, water_roi=None) -> tuple[float, float]`
  - Estimates linear rescale slope/intercept using air and water ROIs when explicit calibration metadata is absent.
- `measure_abdominal_attenuation(nifti_path, roi=None, fat_threshold=(-190, -30), slope=1, intercept=0, tumor_mask=None) -> tuple[dict, np.ndarray]`
  - Computes HU statistics within fat-range voxels for a specified ROI or entire volume; returns summary metrics plus a fat mask.
- `visualize_fat_regions(nifti_path, z_slice=None, roi=None, fat_threshold=(-190, -30), save_path=None)`
  - Generates a side-by-side matplotlib visualization of the CT slice and fat-mask overlay.
- `verify_hu_calibration(nifti_path_or_image)`
  - Runs sanity checks on HU ranges and tissue proportions, logging warnings if calibration appears suspect.
- `calculate_hu_of_a_tumor(mask, scan, verify_calibration=True) -> float`
  - Applies optional global calibration checks, converts raw intensities to HU, and returns the mean HU over the tumor mask.

### `logging.py`

- `write_results_to_a_file(results, file_path)`
  - Persists dictionary or list results as JSON. Starts a new file on first write; appends subsequent payloads.

### `mass_size_calculator.py`

- `class MassSizeCalculator`
  - `calculate(mask, voxel_spacing, method, unit="mm") -> float` class method exposes the main API.
  - Supported `method` values:
    - `"3d"`: Compute spherical-equivalent diameter from 3D volume.
    - `"2d"`: Use the largest axial slice area.
    - `"bounding_circle"`: Fit a circle to the 2D projection boundary.
  - Units can be returned in millimeters or centimeters.

## Notes

- `core/integrations/file_management.py` currently serves as a placeholder; no public API is exposed yet.
- TotalSegmentator and Merlin dependencies must be available in the runtime environment for the segmentation and VQA helpers.
- Azure helpers expect credential constants in `keys/gehc_azure_keys.py`.
