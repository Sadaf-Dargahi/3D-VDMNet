# 3D-VDMNet

Code for *3D-VDMNet: Multi-Cohort Anatomy-Guided Learning for Single Phase-Encoding Diffusion MRI Distortion Correction* (Sedigheh Dargahi, Christian Desrosiers, Sylvain Bouix).

3D-VDMNet is a residual 3D U-Net that predicts a voxel displacement map (VDM, in mm along the phase-encoding axis) from a distorted b0 image and a T1-weighted image registered to it. The VDM corrects the b0 geometrically with Jacobian intensity modulation and can be converted to a field map for FSL EDDY. Training uses TOPUP-derived reference VDMs; inference needs only the distorted b0 and the T1 image.

This is a research code release accompanying the manuscript, not an installable package.

## Repository structure

```text
preprocessing/{internal,external}/<cohort>/
    input_preparation/   b0 extraction, resampling to the NIMH grid, T1 masks, T1-to-b0 registration
    topup_field/         TOPUP field from the reversed phase-encoding b0 pair
    reference_vdm/       compute_vdm -> apply_vdm -> compute_jacobian -> jacobian_intensity_correction
training/train_and_evaluate.py     HDF5 construction, model, training, internal test evaluation
inference/<cohort>/                run_<cohort>_inference.py and its cohort-specific core module
model_weights/best_model.pth       pretrained 3D-VDMNet weights
configs/topup/                     TOPUP acquisition parameters (reversed PE, Synb0-DisCo)
baselines/synb0/                   Synb0-DisCo comparison
ablation/{loss_terms,t1_guidance}/ ablation studies
evaluation/                        physical VDM error, histogram similarity, statistics, T1-FA MI
downstream/eddy_dtifit/            FSL EDDY and DTIFIT
visualization/                     manuscript figures 2-5
```

Internal cohorts: `nimh`, `hearing_loss`, `qtab`, `upper_limb`. External cohorts: `csdsi`, `massive`, `ageility`.

## Requirements

- Python packages in `requirements.txt`, with a PyTorch build matching your CUDA installation (a GPU is needed for training and inference).
- FSL, FastSurfer with a FreeSurfer license, FreeSurfer `mri_convert`, Docker or Apptainer, and [Synb0-DisCo](https://github.com/MASILab/Synb0-DISCO).
- Bash and standard Unix tools.

`requirements.txt` constrains NumPy and Matplotlib for compatibility with the code; other versions are not pinned and the environment has not been fully version-verified.

## Data

All datasets are public and must be obtained from their sources; no imaging data or derived results are included.

| Cohort | Source | Role |
|---|---|---|
| NIMH Healthy Volunteers | OpenNeuro ds004215 | training / validation / test |
| QTAB | OpenNeuro ds004146 | training / validation / test |
| Hearing Loss Connectome | OpenNeuro ds005026 | training / validation / test |
| Upper Limb Dystonia | OpenNeuro ds006395 | training / validation / test |
| CS-DSI | OpenNeuro ds004737 | external test (20 subjects) |
| Age-ility | [NITRC](https://www.nitrc.org/frs/?group_id=911) | external test (131 acquisitions) |
| MASSIVE | Froeling et al., MRM 2017 | external test (18 inference sessions; EDDY/DTIFIT uses selected sessions 1–8) |

All images are resampled to the NIMH-HV EPI grid (2.0 × 1.8125 × 1.8125 mm³); VDMs use the NIMH-HV total readout time (0.040356 s).

Paths in the scripts are placeholders (`/path/to/your/...`) for this layout:

```text
project_root/
├── train_data/<NIMH|twins|hearingloss|upperlimb>/   (twins = QTAB)
├── external_data/<CS-DSI|age-ility|MASSIVE>/
├── shared_h5/          HDF5 files and fixed splits
└── results/            training, inference, EDDY, and ablation outputs
```

TOPUP acquisition parameters are in `configs/topup/` (`acq_params_reverse_pe.txt` for reversed phase-encoding TOPUP, `acq_params_synb0.txt` for Synb0-DisCo; NIMH-HV readout time for all cohorts); EDDY acquisition and fixed index files are next to each EDDY script, while the MASSIVE workflow generates per-session `index.txt` files in its prepared subject directories. The NIMH-HV EDDY script also needs a brain mask per subject on the NIMH grid, named `<subject>_brain_mask_mask.nii.gz` (FSL BET `-m` output), in `EDDY_mask_directory`; the other EDDY scripts create their masks with BET. Replace the participant placeholders (`REFERENCE_SUBJECT_ID`, which defines the reference grid, and the `*_SUBJECT_ID_*` labels in the qualitative-figure script) with values from your data.

## Usage

1. **Preprocessing.** Run `input_preparation`, `topup_field`, and `reference_vdm` for each cohort. The shell scripts contain ordered stages and should be run stage by stage.
2. **Training.** `python training/train_and_evaluate.py` builds the HDF5 files and fixed splits (seed 42), trains on the training split, selects the checkpoint with the lowest validation loss (`results/train_results/checkpoints/best_model.pth`), and evaluates the held-out test split.
3. **External inference.** `python inference/<cohort>/run_<cohort>_inference.py` uses the pretrained weights in `model_weights/best_model.pth` (located relative to the repository, independent of the working directory).
4. **Synb0-DisCo baseline.** `baselines/synb0/<group>/<cohort>/run_synb0_<cohort>.sh`.
5. **Evaluation and figures.** Scripts in `evaluation/`, `downstream/eddy_dtifit/`, and `visualization/` (Fig. 2: `plot_mse_distributions.py`; Fig. 3: `plot_qualitative_results.py`, then `plot_qualitative_results_compact.py`; Fig. 4: `plot_vdm_histograms.py`; Fig. 5: `assemble_t1_fa_figure.py`, from FSLeyes screenshots). The training and inference scripts report VDM MSE normalized by the mean absolute TOPUP displacement; `evaluation/compute_physical_vdm_mse.py` reports it in mm².

### Statistical analysis

`evaluation/statistical_analysis.py` performs the six pooled paired Wilcoxon tests for Table II and eight two-sided paired t-tests for Table III, with separate Holm corrections. It uses subject/session-level CSVs containing dataset and subject identifiers with the raw VDM MSE, Bhattacharyya coefficient, corrected-b0 MSE, T1-to-b0 MI, and T1-to-FA MI measurements; their locations under `--input-root` are defined at the top of the script. The four internal split JSON files must contain `train_sids`, `val_sids`, and `test_sids`. These inputs contain participant-level information and are not included in the repository.

```bash
python evaluation/statistical_analysis.py \
  --input-root /path/to/result-csvs \
  --split-root /path/to/split-jsons \
  --output-dir /path/to/statistical-outputs
```

## Ablation studies

Each script follows the training workflow and writes to `results/ablation/<folder>/<script name>`.

| `loss_terms/` | Loss terms | `t1_guidance/` | T1 input | T1–b0 MI loss |
|---|---|---|---|---|
| `l1_only` | VDM L1 | `t1_input_only` | yes | no |
| `l1_grad` | + VDM gradient | `t1_loss_only` | no | yes |
| `l1_ssim` | + b0 SSIM | `no_t1` | no | no |
| `l1_mi` | + T1–b0 MI | | | |
| `l1_ssim_mi` | + SSIM + MI | | | |
| `l1_grad_mi` | + gradient + MI | | | |

The training and ablation scripts incorporate training/validation protocol corrections. Model optimization uses the training split, while validation is used for model selection. The training, validation, and test splits are non-overlapping.

## Pretrained model

The pretrained 3D-VDMNet weights are included in `model_weights/best_model.pth` (PyTorch state dictionary, 5.8 MB; SHA-256 `397503345e4034ce7fc8a14169cf45f3e5adc3d165792c8b6153c8a2a9135513`). The model takes the normalized b0 and T1 images (two channels) on the NIMH-HV grid and outputs the VDM in mm. Retraining saves new checkpoints to `results/train_results/checkpoints/`; the released file is never overwritten.

## Citation

Citation details will be added on publication.

## Acknowledgments

We thank the investigators and participants of the NIMH Healthy Volunteers, QTAB, Hearing Loss Connectome, Upper Limb Dystonia, CS-DSI, Age-ility, and MASSIVE studies. This work uses FSL, FastSurfer, FreeSurfer, Synb0-DisCo, PyTorch, and MONAI; please follow their licenses and citation requirements.

## License

No license has been assigned yet. Please contact the authors regarding reuse.
