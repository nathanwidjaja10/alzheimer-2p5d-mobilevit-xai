# Code for a leakage-free, domain-gap-aware 2.5D MobileViT pipeline for three-class Alzheimer's staging

Code, trained checkpoints, and summary result tables for the manuscript *Beyond the Accuracy Ceiling: A Leakage-Free,
Domain-Gap-Aware 2.5D MobileViT Pipeline for Three-Class Alzheimer's Detection with Faithfulness-Tested Explainability*
(Widjaja JA, Hareva DH, for the Alzheimer's Disease Neuroimaging Initiative). Citation details: [to be added].

> **Research code, not a medical device.** Nothing here is validated for clinical use. The model was trained on OASIS-3
> and collapses on ADNI1 (macro-F1 40.59%); the manuscript reports this as a result, not as a defect to hide.

## What is in this repository, and what is not

| Included | Not included |
|---|---|
| Four Jupyter notebooks (Stage 1, the main two-stage 2.5D notebook, the preliminary APOE re-encoding experiment, the XAI benchmark) | OASIS-3 and ADNI images, clinical covariate tables, slice caches |
| Three trained checkpoints (about 187 MB in total) | Subject, session, and scan identifiers, split lists, per-session model outputs, derived feature matrices |
| Summary result tables and plots (`checkpoints/`), `retrain.log`, corrected run metadata | The ADNI1 scan list (the subset is a convenience sample; request it through ADNI's derived-data procedure) |
| `tools/bench_cpu_latency.py`, `tools/xai_qualitative_comparison_figure.py`, requirements | FastSurfer / FreeSurfer outputs |

OASIS-3 and ADNI are governed by data use agreements and are not redistributed here (see `NOTICE`). The notebooks
regenerate the split (from a fixed random seed) and every derived file from the licensed data.

**Notebook outputs were edited for release.** Identifiers printed in the saved outputs were replaced by placeholders of the
same length (`OAS3####_MR_d####`, `###_S_####`, `I#####`), the local path became `<PROJECT_ROOT>`, and the figures that show
participant MRI slices were replaced by a one-line note. Charts, curves, and tables were kept. The notebooks were **not** re-run
for this release; the saved outputs are those of the original runs.

## Files

| File | Purpose |
|---|---|
| `mobilevit_alzheimer_2D stage 1.ipynb` | Label analysis of OASIS-3 (UDSb4 CDR table) and the standalone 2D slice classifier (Stage 1); checkpoint `checkpoints/best_model.pt` |
| `mobilevit_alzheimer_2,5D 2stage streamlined.ipynb` | Main notebook: subject-level split, Stage 1 (load-or-train), Stage 2 (2.5D, gated-attention MIL, covariate branch), decision rules, calibration, OOD gate, ablations, ADNI1 external validation; checkpoint `checkpoints/best_model_v2_unified.pt` |
| `mobilevit_alzheimer_2,5D 2stage streamlined_experiment_apoe.ipynb` | Preliminary APOE epsilon-2/3/4 re-encoding (Online Resource 2, S4); checkpoint `checkpoints/best_model_v2_unified_apoe_e2e3.pt` |
| `xai_gradcam_anatomical_benchmark.ipynb` | Grad-CAM, HiResCAM, and Integrated Gradients faithfulness and anatomical-grounding benchmark against FreeSurfer `aseg.mgz` labels |
| `tools/bench_cpu_latency.py` | Single-thread CPU latency of the 2.5D model (run from the repository root, with no other heavy process running) |
| `tools/xai_qualitative_comparison_figure.py` | Builds the qualitative XAI comparison figure for one session |
| `checkpoints/*.csv`, `*.png`, `diagnostic_audit.json` | Aggregate results and plots behind the tables and figures |
| `checkpoints/training_metadata_v2_unified*.json` | Run metadata, with three descriptive fields corrected (see below) |
| `checkpoints/retrain.log` | Console log of the run that produced the released Stage 2 checkpoint |
| `SHA256SUMS.txt` | Checksums of every file in this release |

## Running it

Python 3.10 was used. Install `requirements.txt` (unpinned) or `requirements-lock.txt` (the pinned research environment).
Training and evaluation were run on a MacBook Air M3 with Apple Metal Performance Shaders; CUDA and CPU are also selected
automatically. MPS has no deterministic kernels, so a re-run will not reproduce the numbers bit for bit.

Set `ALZHEIMER_BASE_DIR` to a working directory that holds the licensed data. The two notebooks that start from `brain.mgz`
volumes expect different layouts:

* main, APOE, and XAI notebooks: `oasis_data/{freesurfer_data,slice_cache,clinical_metadata.json}`,
  `adni_data/{freesurfer_data,slice_cache,clinical_metadata.json}`, and `checkpoints/`;
* the Stage 1 notebook: `freesurfer_data/`, `slice_cache/`, `clinical_metadata.json`, and the OASIS-3 `UDSb4_cdr.csv`
  under `oasis-scripts-master/OASIS3_data_files/scans/`.

Suggested order: Stage 1 notebook (optional, its checkpoint is included), main notebook, APOE notebook, XAI notebook.
The main notebook loads an existing checkpoint when one is present and trains otherwise.

## Reading the saved outputs: known differences

These are differences between what a saved notebook output shows and what the manuscript reports. The manuscript's numbers
follow the sources named here.

1. **Stage 2 training history.** `checkpoints/retrain.log` is the complete run (50-epoch budget; best epoch 46, then four
   epochs without improvement). The checkpoint stores the history only up to the best epoch, so the main notebook reports
   "best epoch 46 of 46 recorded" and its integrity check prints `[FAIL] best epoch is not the final epoch -- run appears
   interrupted`. That message is an artifact of the truncated history, not an interrupted run.
2. **Stage 1 checkpoint selection.** The released Stage 1 checkpoint was selected on the raw validation session-level
   macro-F1, as the manuscript states (it stores no EMA value; the notebook shows `EMA 0.00%` when loading it). The Stage 1
   loop in the current main notebook (Cell 10) defaults to an EMA-smoothed macro-F1 (alpha = 0.5) if you retrain Stage 1, so a
   retrained Stage 1 may select a different epoch.
3. **Run metadata.** The metadata file written by the notebook described the Stage 1 criterion as EMA, listed the slice
   counts with the file-name convention (5 "axial", 3 "coronal"; `brain.mgz` is LIA-oriented, so the first five are
   anatomically coronal), and said demographics are never masked, although the code masks them (p = 0.20 per group).
   The two metadata files here carry the corrected values and a `_corrections` block; the notebooks' writer cell was fixed in
   the same way, and the saved output line that printed the slice counts was updated to anatomical names. No result,
   threshold, or hyper-parameter was changed.
4. **Older evaluation in `retrain.log`.** The log also contains an earlier evaluation of the same run (for example 74.60%
   internal macro-F1 for the full multimodal configuration and calibrated thresholds T_AD = 0.17, T_MCI = 0.43). The
   manuscript's primary configuration is image-only argmax; use the CSVs in `checkpoints/` and the main notebook for the
   reported figures.

## License and data use

The authors' code and the trained weights are licensed under the **PolyForm Noncommercial License 1.0.0** (`LICENSE`).
Third-party material, the OASIS-3 and ADNI acknowledgments, and the terms for the initial MobileViT weights are in `NOTICE`.
Use of OASIS-3 and ADNI requires accepting their own data use agreements.
