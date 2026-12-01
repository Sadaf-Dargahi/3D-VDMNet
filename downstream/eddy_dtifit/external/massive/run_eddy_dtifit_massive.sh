#!/usr/bin/env bash
# EDDY/DTIFIT workflow for the external MASSIVE cohort.
# Inputs: AP DWI, b-vectors, b-values, masks, VDMs, index, and acquisition parameters.

# Reference: FSL EDDY user guide, https://fsl.fmrib.ox.ac.uk/fsl/docs/diffusion/eddy/users_guide/index.html


# TOPUP reference: preprocessing/external/massive/topup_field/estimate_topup_field_massive.sh


topup_base_directory="/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM"

eddy_directory="/path/to/your/project_root/results/EDDY/external/MASSIVE/meanvolume"

mkdir -p "$eddy_directory"

shopt -s nullglob

for session_dir in "$topup_base_directory"/ses_*; do

    session_name=$(basename "$session_dir")

    topupcorrected_directory="$session_dir/TOPUP_RESULTS_new"

    corrected_file="$topupcorrected_directory/topup_b0_corrected.nii.gz"

    mean_b0="$eddy_directory/${session_name}_AP_meanb0.nii.gz"

    echo "---------------------------------------------"
    echo "Session:            $session_name"
    echo "TOPUP corrected b0: $corrected_file"
    echo "Mean b0 output:     $mean_b0"

    if [[ ! -f "$corrected_file" ]]; then
        echo "ERROR: Cannot find:"
        echo "$corrected_file"
        echo "Skipping session."
        continue
    fi

    fslmaths "$corrected_file" -Tmean "$mean_b0"

    if [[ -f "$mean_b0" ]]; then
        echo "Mean corrected b0 created:"
        echo "$mean_b0"
    else
        echo "ERROR: Mean b0 was not created."
    fi

done


# Use the existing binary mask in the undistorted TOPUP-corrected space.

eddy_directory="/path/to/your/project_root/results/EDDY/external/MASSIVE/meanvolume"
mask_directory="/path/to/your/project_root/results/EDDY/external/MASSIVE/masks"

mkdir -p "$mask_directory"

for eddy_output_file in "$eddy_directory"/*_AP_meanb0.nii.gz; do
    subject_name=$(basename "$eddy_output_file" | sed 's/_AP_meanb0.nii.gz//')

    mask_output_file="$mask_directory/${subject_name}_brain_mask.nii.gz"

    echo "Processing subject: $subject_name"
    echo "Eddy output file path: $eddy_output_file"
    echo "Mask output file path: $mask_output_file"

        bet "$eddy_output_file" "$mask_output_file" -m -f 0.2

    echo "Brain mask created for subject: $subject_name"
done


# `select_dwi_volumes_massive.sh` selects b0, b500, and b1000 volumes for the first eight sessions.


# Resample MASSIVE DWI data to NIMH space before applying the existing masks.


# Resample only the test subjects to the NIMH grid

parent_directory="/path/to/your/project_root/results/EDDY/external/MASSIVE/DWI_selected_MASSIVE"

prediction_directory="/path/to/your/project_root/results/external_inference/MASSIVE/inference_massive/test_predictions"

NIMH_REF="/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/b0_masked/AP_sub-REFERENCE_SUBJECT_ID_b0_masked.nii.gz"

output_root="/path/to/your/project_root/results/EDDY/external/MASSIVE/DWI_NIMHspace"

FSL_BIN="/path/to/your/fsl/bin"

APPLYXFM4D="$FSL_BIN/applyxfm4D"
FSLVAL="$FSL_BIN/fslval"
FSLROI="$FSL_BIN/fslroi"

mkdir -p "$output_root"

# Use an identity transform to resample the DWI onto the NIMH grid without
# rotation or translation.

identity_mat="$output_root/identity.mat"

cat > "$identity_mat" <<EOF
1 0 0 0
0 1 0 0
0 0 1 0
0 0 0 1
EOF


shopt -s nullglob

vdm_files=(
    "$prediction_directory"/sub_*_predicted_vdm.nii.gz
)

if [[ ${#vdm_files[@]} -eq 0 ]]; then
    echo "ERROR: No predicted VDM files found:"
    echo "$prediction_directory/sub_*_predicted_vdm.nii.gz"
    exit 1
fi


echo "======================================================"
echo "TWINS DWI -> NIMH grid"
echo "======================================================"
echo "Number of predicted VDM subjects: ${#vdm_files[@]}"
echo "Reference:"
echo "$NIMH_REF"
echo "Output:"
echo "$output_root"
echo "======================================================"


for vdm_file in "${vdm_files[@]}"; do


    vdm_name=$(basename "$vdm_file")

    subject_from_vdm="${vdm_name%_predicted_vdm.nii.gz}"

    subject_name="$subject_from_vdm"


    echo ""
    echo "======================================================"
    echo "VDM subject:     $subject_from_vdm"
    echo "Dataset subject: $subject_name"
    echo "======================================================"


    dwi_directory="$parent_directory/$subject_name"

    dwi_matches=(
        "$dwi_directory"/S*-Pp_b0-b500-b1000.nii.gz
    )

    if [[ ${#dwi_matches[@]} -ne 1 ]]; then
        echo "ERROR: Expected exactly one MASSIVE DWI for $subject_name"
        echo "Found: ${#dwi_matches[@]}"
        printf '%s\n' "${dwi_matches[@]}"
        continue
    fi

    dwi="${dwi_matches[0]}"

    dwi_base="${dwi%.nii.gz}"

    bval="${dwi_base}.bval"
    bvec="${dwi_base}.bvec"


    missing=0

    for f in "$dwi" "$bvec" "$bval" "$vdm_file"; do

        if [[ ! -s "$f" ]]; then
            echo "MISSING:"
            echo "$f"
            missing=1
        fi

    done

    if [[ "$missing" -eq 1 ]]; then
        echo "Skipping $subject_name"
        continue
    fi


    subject_out="$output_root/$subject_name"

    mkdir -p "$subject_out"


    dwi_nimh="$subject_out/${subject_name}_dwi_NIMH.nii.gz"

    bvec_nimh="$subject_out/${subject_name}_dwi_NIMH.bvec"

    bval_nimh="$subject_out/${subject_name}_dwi_NIMH.bval"

    first_b0_nimh="$subject_out/${subject_name}_firstvolume_NIMH.nii.gz"


    native_dim1=$("$FSLVAL" "$dwi" dim1)
    native_dim2=$("$FSLVAL" "$dwi" dim2)
    native_dim3=$("$FSLVAL" "$dwi" dim3)
    native_dim4=$("$FSLVAL" "$dwi" dim4)

    echo "Native DWI dimensions:"
    echo "${native_dim1} x ${native_dim2} x ${native_dim3} x ${native_dim4}"


    # Apply the same identity transform to every volume.

    echo "Resampling full DWI to NIMH grid..."

    "$APPLYXFM4D" \
        "$dwi" \
        "$NIMH_REF" \
        "$dwi_nimh" \
        "$identity_mat" \
        -singlematrix


    if [[ ! -s "$dwi_nimh" ]]; then
        echo "ERROR: DWI resampling failed for $subject_name"
        continue
    fi


    # Resampling does not alter b-values.

    cp "$bval" "$bval_nimh"


    # The identity transform introduces no spatial rotation, so the b-vectors
    # are copied unchanged.

    cp "$bvec" "$bvec_nimh"


    "$FSLROI" \
        "$dwi_nimh" \
        "$first_b0_nimh" \
        0 1


    dim1=$("$FSLVAL" "$dwi_nimh" dim1)
    dim2=$("$FSLVAL" "$dwi_nimh" dim2)
    dim3=$("$FSLVAL" "$dwi_nimh" dim3)
    dim4=$("$FSLVAL" "$dwi_nimh" dim4)

    echo ""
    echo "NIMH-space DWI dimensions:"
    echo "${dim1} x ${dim2} x ${dim3} x ${dim4}"


    number_bvals=$(wc -w < "$bval_nimh")

    number_bvecs=$(awk 'NR==1 {print NF}' "$bvec_nimh")

    echo ""
    echo "Number of DWI volumes: $dim4"
    echo "Number of bvals:       $number_bvals"
    echo "Number of bvecs:       $number_bvecs"


    if [[ "$dim4" -ne "$number_bvals" ]]; then
        echo "WARNING:"
        echo "Number of bvals does not equal number of DWI volumes."
    fi

    if [[ "$dim4" -ne "$number_bvecs" ]]; then
        echo "WARNING:"
        echo "Number of bvecs does not equal number of DWI volumes."
    fi


    if [[ "$dim1" -eq 128 &&
          "$dim2" -eq 128 &&
          "$dim3" -eq 80 ]]; then

        echo "Spatial dimensions are correct: 128 x 128 x 80"

    else

        echo "WARNING:"
        echo "Expected 128 x 128 x 80"
        echo "Obtained $dim1 x $dim2 x $dim3"

    fi


    echo ""
    echo "Created:"
    echo "DWI:   $dwi_nimh"
    echo "bvecs: $bvec_nimh"
    echo "bvals: $bval_nimh"
    echo "QC b0: $first_b0_nimh"

done


echo ""
echo "======================================================"
echo "Finished."
echo "======================================================"


set -euo pipefail

ROOT="/path/to/your/project_root/results/EDDY/external/MASSIVE/DWI_NIMHspace"

FSLVAL="/path/to/your/fsl/bin/fslval"

find "$ROOT" -type f -name "sub_*_dwi_NIMH.nii.gz" | sort | while read -r dwi; do

    outdir=$(dirname "$dwi")

    dim4=$("$FSLVAL" "$dwi" dim4)

    index_file="$outdir/index.txt"

    awk -v n="$dim4" 'BEGIN {
        for (i=1; i<=n; i++) {
            printf "1"
            if (i<n) printf " "
        }
        printf "\n"
    }' > "$index_file"

    echo "-----------------------------------------"
    echo "DWI:   $dwi"
    echo "dim4:  $dim4"
    echo "index: $index_file"
    echo "entries: $(wc -w < "$index_file")"

done


# 1) Run EDDY with the 3D-VDMNet predicted VDMs
# 2) Run DTIFIT on the EDDY outputs
# 3) Calculate DTIFIT metrics and save CSV


parent_directory="/path/to/your/project_root/results/EDDY/external/MASSIVE/DWI_NIMHspace"

EDDY_mask_directory="/path/to/your/project_root/results/EDDY/external/MASSIVE/masks"

our_vdm_directory="/path/to/your/project_root/results/external_inference/MASSIVE/inference_massive/test_predictions"

acqp_file="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/acq_param.txt"
eddy_output_root="/path/to/your/project_root/results/EDDY/external/MASSIVE/our_VDM_EDDY"

dtifit_output_root="$eddy_output_root"

csv_out="$eddy_output_root/our_VDM_dtifit_metrics.csv"

SUBJECT_FILTER="${SUBJECT_FILTER:-}"

# If FORCE=1, rerun eddy and dtifit even if outputs already exist
FORCE="${FORCE:-0}"

voxel_size_y=1.8125
readout_time=0.040356

FSL_BIN="/path/to/your/fsl/bin"

EDDY="$FSL_BIN/eddy_cuda"
DTIFIT="$FSL_BIN/dtifit"
FSLMATHS="$FSL_BIN/fslmaths"
FSLVAL="$FSL_BIN/fslval"
FSLSTATS="$FSL_BIN/fslstats"

mkdir -p "$eddy_output_root"

echo "======================================================"
echo " 3D-VDMNet EDDY + DTIFIT + metrics pipeline"
echo "======================================================"
echo "VDM directory:      $our_vdm_directory"
echo "EDDY output root:   $eddy_output_root"
echo "DTIFIT output root: $dtifit_output_root"
echo "CSV output:         $csv_out"
echo "FORCE:              $FORCE"
echo "SUBJECT_FILTER:     ${SUBJECT_FILTER:-none}"
echo "======================================================"
echo ""

for exe in "$EDDY" "$DTIFIT" "$FSLMATHS" "$FSLVAL" "$FSLSTATS"; do
  if [[ ! -x "$exe" ]]; then
    echo "ERROR: Required executable not found or not executable:"
    echo "$exe"
    exit 1
  fi
done

if [[ ! -s "$acqp_file" ]]; then
  echo "ERROR: Missing required file:"
  echo "$acqp_file"
  exit 1
fi

shopt -s nullglob
vdm_files=( "$our_vdm_directory"/*_predicted_vdm.nii.gz )

if [[ ${#vdm_files[@]} -eq 0 ]]; then
  echo "ERROR: No *_predicted_vdm.nii.gz files found in:"
  echo "$our_vdm_directory"
  exit 1
fi

echo ""
echo "Found ${#vdm_files[@]} predicted VDM files in test_predictions:"
for f in "${vdm_files[@]}"; do
  echo "  $(basename "$f")"
done
echo ""

EXPECTED_N_TEST=8

if [[ ${#vdm_files[@]} -ne "$EXPECTED_N_TEST" ]]; then
  echo "WARNING: Expected $EXPECTED_N_TEST selected sessions, but found ${#vdm_files[@]} VDM files."
  echo "The script will process only the VDM files found in:"
  echo "$our_vdm_directory"
  echo ""
fi

echo "subject,FA_mean,FA_std,MD_mean,MD_std,AD_mean,AD_std,RD_mean,RD_std,L1_mean,L2_mean,L3_mean,MO_mean,S0_mean" > "$csv_out"

processed_eddy=0
processed_dtifit=0
processed_metrics=0
skipped=0

for vdm_mm in "${vdm_files[@]}"; do

  vdm_name=$(basename "$vdm_mm")

  subject_name_from_vdm="${vdm_name%_predicted_vdm.nii.gz}"

  subject_name="$subject_name_from_vdm"
  session_num="${subject_name#sub_}"

  if (( session_num < 1 || session_num > 8 )); then
      echo "Skip $subject_name: no selected b0/b500/b1000 DWI for this session."
      continue
  fi

  SUBJECT_FILTER_NORM="$SUBJECT_FILTER"

  if [[ -n "$SUBJECT_FILTER" && "$subject_name" != "$SUBJECT_FILTER_NORM" ]]; then
    echo "Skip $subject_name because SUBJECT_FILTER=$SUBJECT_FILTER"
    continue
  fi

  start_time=$(date +%s.%N)

  echo ""
  echo "======================================================"
  echo "Subject from VDM: $subject_name_from_vdm"
  echo "Dataset subject:  $subject_name"
  echo "VDM:              $vdm_mm"
  echo "======================================================"


  subject_directory="$parent_directory/$subject_name"

  dwi_file="$subject_directory/${subject_name}_dwi_NIMH.nii.gz"

  bvecs_file="$subject_directory/${subject_name}_dwi_NIMH.bvec"

  bvals_file="$subject_directory/${subject_name}_dwi_NIMH.bval"

  index_file="$subject_directory/index.txt"

  session_num="${subject_name#sub_}"

  mask_file="$EDDY_mask_directory/ses_${session_num}_brain_mask_mask.nii.gz"


  echo "Checking required inputs"

  missing=0
  for f in "$dwi_file" "$bvecs_file" "$bvals_file" "$mask_file" "$index_file" "$acqp_file" "$vdm_mm"; do
    if [[ ! -s "$f" ]]; then
      echo "  MISSING/EMPTY: $f"
      missing=1
    fi
  done

  if [[ $missing -eq 1 ]]; then
    echo "SKIP $subject_name because required inputs are missing."
    skipped=$((skipped + 1))
    continue
  fi


  dwi_dim4=$("$FSLVAL" "$dwi_file" dim4)

  number_index=$(wc -w < "$index_file")

  echo "DWI volumes:   $dwi_dim4"
  echo "Index entries: $number_index"

  if [[ "$dwi_dim4" -ne "$number_index" ]]; then
    echo "ERROR: index.txt length does not match DWI dim4"
    echo "DWI:   $dwi_file"
    echo "Index: $index_file"
    skipped=$((skipped + 1))
    continue
  fi


  # Step 1: Run EDDY

  subject_outdir="$eddy_output_root/$subject_name"
  mkdir -p "$subject_outdir"

  eddy_out_base="$subject_outdir/${subject_name}_EDDY"
  eddy_output_file="${eddy_out_base}.nii.gz"
  eddy_rotated_bvecs="${eddy_out_base}.eddy_rotated_bvecs"
  eddy_log_file="$subject_outdir/${subject_name}_EDDY_log.txt"

  vdm_convto_FMhz="$subject_outdir/${subject_name}_our_vdm_convto_FMhz.nii.gz"

  if [[ "$FORCE" != "1" && -s "$eddy_output_file" && -s "$eddy_rotated_bvecs" ]]; then
    echo "EDDY already exists. Skipping eddy:"
    echo "$eddy_output_file"
  else
    scale=$(awk -v rt="$readout_time" -v vy="$voxel_size_y" 'BEGIN{printf "%.10f", rt*vy}')

    echo "Converting VDM(mm) to field map(Hz)"
    echo "Formula: field_Hz = VDM_mm / (readout_time * voxel_size_y)"
    echo "scale = $scale"

    "$FSLMATHS" "$vdm_mm" -div "$scale" "$vdm_convto_FMhz"

    if [[ ! -s "$vdm_convto_FMhz" ]]; then
      echo "SKIP $subject_name: VDM to Hz conversion failed."
      skipped=$((skipped + 1))
      continue
    fi

    dim4=$("$FSLVAL" "$vdm_convto_FMhz" dim4 2>/dev/null || echo 1)

    if [[ "${dim4:-1}" -gt 1 ]]; then
      echo "SKIP $subject_name: field map is 4D with dim4=$dim4, but eddy expects 3D."
      skipped=$((skipped + 1))
      continue
    fi

    FIELD_NOEXT="$vdm_convto_FMhz"
    FIELD_NOEXT="${FIELD_NOEXT%.gz}"
    FIELD_NOEXT="${FIELD_NOEXT%.nii}"

    echo "Running eddy..."
    echo "Field for eddy: $FIELD_NOEXT"
    echo "Output base:    $eddy_out_base"
    echo "Log file:       $eddy_log_file"

    "$EDDY" -v \
      --imain="$dwi_file" \
      --mask="$mask_file" \
      --index="$index_file" \
      --acqp="$acqp_file" \
      --bvecs="$bvecs_file" \
      --bvals="$bvals_file" \
      --niter=8 \
      --fwhm=10,8,4,2,0,0,0,0 \
      --repol \
      --mporder=0 \
      --field="$FIELD_NOEXT" \
      --flm=quadratic \
      --out="$eddy_out_base" > "$eddy_log_file" 2>&1

    if [[ $? -ne 0 ]]; then
      echo "EDDY FAILED for $subject_name"
      echo "Last log lines:"
      tail -n 120 "$eddy_log_file" || true
      skipped=$((skipped + 1))
      continue
    fi

    if [[ -s "$eddy_output_file" && -s "$eddy_rotated_bvecs" ]]; then
      echo "EDDY OK:"
      echo "$eddy_output_file"
      processed_eddy=$((processed_eddy + 1))
    else
      echo "EDDY finished but expected outputs are missing."
      echo "Expected:"
      echo "$eddy_output_file"
      echo "$eddy_rotated_bvecs"
      echo "Last log lines:"
      tail -n 120 "$eddy_log_file" || true
      skipped=$((skipped + 1))
      continue
    fi
  fi

  # Step 2: Run DTIFIT

  subject_dtifit_outdir="$subject_outdir"

  dtifit_out_base="$subject_dtifit_outdir/${subject_name}_DTIFIT"
  dtifit_log_file="$subject_dtifit_outdir/${subject_name}_DTIFIT_log.txt"

  FA="${dtifit_out_base}_FA.nii.gz"
  MD="${dtifit_out_base}_MD.nii.gz"
  L1="${dtifit_out_base}_L1.nii.gz"
  L2="${dtifit_out_base}_L2.nii.gz"
  L3="${dtifit_out_base}_L3.nii.gz"
  MO="${dtifit_out_base}_MO.nii.gz"
  S0="${dtifit_out_base}_S0.nii.gz"

  AD="${dtifit_out_base}_AD.nii.gz"
  RD="${dtifit_out_base}_RD.nii.gz"

  if [[ "$FORCE" != "1" && -s "$FA" && -s "$MD" && -s "$L1" && -s "$L2" && -s "$L3" ]]; then
    echo "DTIFIT already exists. Skipping dtifit:"
    echo "$FA"
  else
    echo "Running dtifit..."
    echo "Input eddy file: $eddy_output_file"
    echo "Rotated bvecs:   $eddy_rotated_bvecs"
    echo "Output base:     $dtifit_out_base"
    echo "Log file:        $dtifit_log_file"

    "$DTIFIT" \
      -k "$eddy_output_file" \
      -o "$dtifit_out_base" \
      -m "$mask_file" \
      -r "$eddy_rotated_bvecs" \
      -b "$bvals_file" \
      --save_tensor \
      > "$dtifit_log_file" 2>&1

    if [[ $? -ne 0 ]]; then
      echo "DTIFIT FAILED for $subject_name"
      echo "Last log lines:"
      tail -n 80 "$dtifit_log_file" || true
      skipped=$((skipped + 1))
      continue
    fi

    if [[ -s "$FA" && -s "$MD" && -s "$L1" && -s "$L2" && -s "$L3" ]]; then
      echo "DTIFIT OK:"
      echo "$FA"
      processed_dtifit=$((processed_dtifit + 1))
    else
      echo "DTIFIT finished but required outputs are missing."
      echo "Last log lines:"
      tail -n 80 "$dtifit_log_file" || true
      skipped=$((skipped + 1))
      continue
    fi
  fi

  # Step 3: Create AD and RD maps

  if [[ "$FORCE" == "1" || ! -s "$AD" ]]; then
    echo "Creating AD map: AD = L1"
    "$FSLMATHS" "$L1" -mul 1 "$AD"
  fi

  if [[ "$FORCE" == "1" || ! -s "$RD" ]]; then
    echo "Creating RD map: RD = (L2 + L3) / 2"
    "$FSLMATHS" "$L2" -add "$L3" -div 2 "$RD"
  fi

  # Step 4: Calculate metrics

  echo "Calculating DTIFIT metrics..."

  missing_metrics=0
  for f in "$FA" "$MD" "$AD" "$RD" "$L1" "$L2" "$L3" "$MO" "$S0" "$mask_file"; do
    if [[ ! -s "$f" ]]; then
      echo "  Missing metric input: $f"
      missing_metrics=1
    fi
  done

  if [[ $missing_metrics -eq 1 ]]; then
    echo "SKIP metrics for $subject_name because some metric files are missing."
    skipped=$((skipped + 1))
    continue
  fi

  FA_mean=$("$FSLSTATS" "$FA" -k "$mask_file" -M)
  FA_std=$("$FSLSTATS" "$FA" -k "$mask_file" -S)

  MD_mean=$("$FSLSTATS" "$MD" -k "$mask_file" -M)
  MD_std=$("$FSLSTATS" "$MD" -k "$mask_file" -S)

  AD_mean=$("$FSLSTATS" "$AD" -k "$mask_file" -M)
  AD_std=$("$FSLSTATS" "$AD" -k "$mask_file" -S)

  RD_mean=$("$FSLSTATS" "$RD" -k "$mask_file" -M)
  RD_std=$("$FSLSTATS" "$RD" -k "$mask_file" -S)

  L1_mean=$("$FSLSTATS" "$L1" -k "$mask_file" -M)
  L2_mean=$("$FSLSTATS" "$L2" -k "$mask_file" -M)
  L3_mean=$("$FSLSTATS" "$L3" -k "$mask_file" -M)

  MO_mean=$("$FSLSTATS" "$MO" -k "$mask_file" -M)
  S0_mean=$("$FSLSTATS" "$S0" -k "$mask_file" -M)

  echo "$subject_name,$FA_mean,$FA_std,$MD_mean,$MD_std,$AD_mean,$AD_std,$RD_mean,$RD_std,$L1_mean,$L2_mean,$L3_mean,$MO_mean,$S0_mean" >> "$csv_out"

  processed_metrics=$((processed_metrics + 1))

  end_time=$(date +%s.%N)
  elapsed_min=$(awk -v s="$start_time" -v e="$end_time" 'BEGIN{printf "%.2f", (e-s)/60}')

  echo "Metrics saved for $subject_name"
  echo "Processing time: $elapsed_min minutes"

done

echo ""
echo "======================================================"
echo "Pipeline finished."
echo "EDDY newly processed:    $processed_eddy"
echo "DTIFIT newly processed:  $processed_dtifit"
echo "Metrics saved:           $processed_metrics"
echo "Skipped:                 $skipped"
echo "CSV saved at:"
echo "$csv_out"
echo "======================================================"


# 1) Read subject IDs from our_VDM_EDDY/sub-*
# 2) Find the matching TOPUP VDM for each subject
# 3) Run EDDY
# 4) Run DTIFIT
# 5) Calculate DTIFIT metrics


parent_directory="/path/to/your/project_root/results/EDDY/external/MASSIVE/DWI_NIMHspace"

EDDY_mask_directory="/path/to/your/project_root/results/EDDY/external/MASSIVE/masks"

topup_vdm_directory="/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_VDM_B0/VDM"

acqp_file="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/acq_param.txt"
eddy_output_root="/path/to/your/project_root/results/EDDY/external/MASSIVE/topup_VDM_EDDY"

csv_out="$eddy_output_root/topup_VDM_dtifit_metrics.csv"

SUBJECT_FILTER="${SUBJECT_FILTER:-}"
FORCE="${FORCE:-0}"

EXPECTED_N_TEST=8

voxel_size_y=1.8125
readout_time=0.040356

FSL_BIN="/path/to/your/fsl/bin"

EDDY="$FSL_BIN/eddy_cuda"
DTIFIT="$FSL_BIN/dtifit"
FSLMATHS="$FSL_BIN/fslmaths"
FSLVAL="$FSL_BIN/fslval"
FSLSTATS="$FSL_BIN/fslstats"

mkdir -p "$eddy_output_root"


echo "======================================================"
echo " TOPUP-VDM EDDY + DTIFIT + Metrics pipeline"
echo "======================================================"
echo "TOPUP VDM folder: $topup_vdm_directory"
echo "Output root:      $eddy_output_root"
echo "CSV output:       $csv_out"
echo "FORCE:            $FORCE"
echo "SUBJECT_FILTER:   ${SUBJECT_FILTER:-none}"
echo "======================================================"
echo ""


for exe in "$EDDY" "$DTIFIT" "$FSLMATHS" "$FSLVAL" "$FSLSTATS"; do
    if [[ ! -x "$exe" ]]; then
        echo "ERROR: Required executable not found:"
        echo "$exe"
        exit 1
    fi
done


if [[ ! -s "$acqp_file" ]]; then
    echo "ERROR: Missing acq_param file:"
    echo "$acqp_file"
    exit 1
fi


# MASSIVE DWI subjects: sub_1 ... sub_8

shopt -s nullglob

test_subject_dirs=( "$parent_directory"/sub_* )

if [[ ${#test_subject_dirs[@]} -eq 0 ]]; then
    echo "ERROR: No sub_* folders found in:"
    echo "$parent_directory"
    exit 1
fi


echo "Found ${#test_subject_dirs[@]} MASSIVE DWI folders:"
for d in "${test_subject_dirs[@]}"; do
    echo "  $(basename "$d")"
done
echo ""


if [[ ${#test_subject_dirs[@]} -ne "$EXPECTED_N_TEST" ]]; then
    echo "WARNING: Expected $EXPECTED_N_TEST sessions, but found ${#test_subject_dirs[@]}."
fi


CSV_HEADER="subject,FA_mean,FA_std,MD_mean,MD_std,AD_mean,AD_std,RD_mean,RD_std,L1_mean,L2_mean,L3_mean,MO_mean,S0_mean"

echo "$CSV_HEADER" > "$csv_out"

processed_eddy=0
processed_dtifit=0
processed_metrics=0
skipped=0


for subject_directory in "${test_subject_dirs[@]}"; do

    subject_name=$(basename "$subject_directory")

    session_num="${subject_name#sub_}"


    if (( session_num < 1 || session_num > 8 )); then
        echo "Skip $subject_name: only sessions 1-8 are used."
        continue
    fi


    SUBJECT_FILTER_NORM="${SUBJECT_FILTER#sub_}"

    if [[ -n "$SUBJECT_FILTER" && "$session_num" != "$SUBJECT_FILTER_NORM" ]]; then
        echo "Skip $subject_name because SUBJECT_FILTER=$SUBJECT_FILTER"
        continue
    fi


    start_time=$(date +%s.%N)

    echo ""
    echo "======================================================"
    echo "Subject:      $subject_name"
    echo "MASSIVE ses:  ses_$session_num"
    echo "======================================================"


    topup_vdm="$topup_vdm_directory/ses_${session_num}_MASSIVE_TU_VDM.nii.gz"


    # DWI / bval / bvec / index

    dwi_file="$subject_directory/${subject_name}_dwi_NIMH.nii.gz"

    bvecs_file="$subject_directory/${subject_name}_dwi_NIMH.bvec"

    bvals_file="$subject_directory/${subject_name}_dwi_NIMH.bval"

    index_file="$subject_directory/index.txt"


    mask_file="$EDDY_mask_directory/ses_${session_num}_brain_mask_mask.nii.gz"


    echo "Resolved inputs:"
    echo "  DWI:       $dwi_file"
    echo "  bval:      $bvals_file"
    echo "  bvec:      $bvecs_file"
    echo "  index:     $index_file"
    echo "  mask:      $mask_file"
    echo "  TOPUP VDM: $topup_vdm"
    echo "  acqp:      $acqp_file"


    missing=0

    for f in \
        "$dwi_file" \
        "$bvecs_file" \
        "$bvals_file" \
        "$mask_file" \
        "$index_file" \
        "$acqp_file" \
        "$topup_vdm"
    do
        if [[ ! -s "$f" ]]; then
            echo "  MISSING/EMPTY: $f"
            missing=1
        fi
    done

    if [[ $missing -eq 1 ]]; then
        echo "SKIP $subject_name because required inputs are missing."
        skipped=$((skipped + 1))
        continue
    fi


    dwi_dim4=$("$FSLVAL" "$dwi_file" dim4)
    number_index=$(wc -w < "$index_file")

    echo "DWI volumes:   $dwi_dim4"
    echo "Index entries: $number_index"

    if [[ "$dwi_dim4" -ne "$number_index" ]]; then
        echo "ERROR: index.txt length does not match DWI dim4"
        echo "DWI:   $dwi_file"
        echo "Index: $index_file"
        skipped=$((skipped + 1))
        continue
    fi


    # Step 1: Run EDDY

    subject_outdir="$eddy_output_root/$subject_name"
    mkdir -p "$subject_outdir"

    eddy_out_base="$subject_outdir/${subject_name}_EDDY"

    eddy_output_file="${eddy_out_base}.nii.gz"
    eddy_rotated_bvecs="${eddy_out_base}.eddy_rotated_bvecs"
    eddy_log_file="$subject_outdir/${subject_name}_EDDY_log.txt"

    vdm_convto_FMhz="$subject_outdir/${subject_name}_topup_vdm_convto_FMhz.nii.gz"


    if [[ "$FORCE" != "1" &&
          -s "$eddy_output_file" &&
          -s "$eddy_rotated_bvecs" ]]; then

        echo "EDDY already exists. Skipping eddy:"
        echo "$eddy_output_file"

    else

        scale=$(awk \
            -v rt="$readout_time" \
            -v vy="$voxel_size_y" \
            'BEGIN{printf "%.10f", rt*vy}')


        echo "Converting TOPUP VDM(mm) to field map(Hz)"
        echo "Formula: field_Hz = VDM_mm / (readout_time * voxel_size_y)"
        echo "scale = $scale"


        "$FSLMATHS" \
            "$topup_vdm" \
            -div "$scale" \
            "$vdm_convto_FMhz"


        if [[ ! -s "$vdm_convto_FMhz" ]]; then
            echo "SKIP $subject_name: VDM-to-Hz conversion failed."
            skipped=$((skipped + 1))
            continue
        fi


        dim4=$("$FSLVAL" "$vdm_convto_FMhz" dim4 2>/dev/null || echo 1)

        if [[ "${dim4:-1}" -gt 1 ]]; then
            echo "SKIP $subject_name: field map is 4D with dim4=$dim4."
            skipped=$((skipped + 1))
            continue
        fi


        FIELD_NOEXT="$vdm_convto_FMhz"
        FIELD_NOEXT="${FIELD_NOEXT%.gz}"
        FIELD_NOEXT="${FIELD_NOEXT%.nii}"


        echo "Running EDDY..."
        echo "Field:       $FIELD_NOEXT"
        echo "Output base: $eddy_out_base"
        echo "Log:         $eddy_log_file"


        "$EDDY" -v \
            --imain="$dwi_file" \
            --mask="$mask_file" \
            --index="$index_file" \
            --acqp="$acqp_file" \
            --bvecs="$bvecs_file" \
            --bvals="$bvals_file" \
            --niter=8 \
            --fwhm=10,8,4,2,0,0,0,0 \
            --repol \
            --mporder=0 \
            --field="$FIELD_NOEXT" \
            --flm=quadratic \
            --out="$eddy_out_base" \
            > "$eddy_log_file" 2>&1


        if [[ $? -ne 0 ]]; then
            echo "EDDY FAILED for $subject_name"
            tail -n 120 "$eddy_log_file" || true
            skipped=$((skipped + 1))
            continue
        fi


        if [[ -s "$eddy_output_file" &&
              -s "$eddy_rotated_bvecs" ]]; then

            echo "EDDY OK:"
            echo "$eddy_output_file"

            processed_eddy=$((processed_eddy + 1))

        else
            echo "EDDY finished but expected outputs are missing."
            tail -n 120 "$eddy_log_file" || true
            skipped=$((skipped + 1))
            continue
        fi

    fi


    # Step 2: DTIFIT

    dtifit_out_base="$subject_outdir/${subject_name}_DTIFIT"
    dtifit_log_file="$subject_outdir/${subject_name}_DTIFIT_log.txt"

    FA="${dtifit_out_base}_FA.nii.gz"
    MD="${dtifit_out_base}_MD.nii.gz"
    L1="${dtifit_out_base}_L1.nii.gz"
    L2="${dtifit_out_base}_L2.nii.gz"
    L3="${dtifit_out_base}_L3.nii.gz"
    MO="${dtifit_out_base}_MO.nii.gz"
    S0="${dtifit_out_base}_S0.nii.gz"

    AD="${dtifit_out_base}_AD.nii.gz"
    RD="${dtifit_out_base}_RD.nii.gz"


    if [[ "$FORCE" != "1" &&
          -s "$FA" &&
          -s "$MD" &&
          -s "$L1" &&
          -s "$L2" &&
          -s "$L3" ]]; then

        echo "DTIFIT already exists. Skipping."

    else

        echo "Running DTIFIT..."


        "$DTIFIT" \
            -k "$eddy_output_file" \
            -o "$dtifit_out_base" \
            -m "$mask_file" \
            -r "$eddy_rotated_bvecs" \
            -b "$bvals_file" \
            --save_tensor \
            > "$dtifit_log_file" 2>&1


        if [[ $? -ne 0 ]]; then
            echo "DTIFIT FAILED for $subject_name"
            tail -n 80 "$dtifit_log_file" || true
            skipped=$((skipped + 1))
            continue
        fi

    fi


    # AD / RD

    "$FSLMATHS" "$L1" -mul 1 "$AD"

    "$FSLMATHS" "$L2" -add "$L3" -div 2 "$RD"


    FA_mean=$("$FSLSTATS" "$FA" -k "$mask_file" -M)
    FA_std=$("$FSLSTATS" "$FA" -k "$mask_file" -S)

    MD_mean=$("$FSLSTATS" "$MD" -k "$mask_file" -M)
    MD_std=$("$FSLSTATS" "$MD" -k "$mask_file" -S)

    AD_mean=$("$FSLSTATS" "$AD" -k "$mask_file" -M)
    AD_std=$("$FSLSTATS" "$AD" -k "$mask_file" -S)

    RD_mean=$("$FSLSTATS" "$RD" -k "$mask_file" -M)
    RD_std=$("$FSLSTATS" "$RD" -k "$mask_file" -S)

    L1_mean=$("$FSLSTATS" "$L1" -k "$mask_file" -M)
    L2_mean=$("$FSLSTATS" "$L2" -k "$mask_file" -M)
    L3_mean=$("$FSLSTATS" "$L3" -k "$mask_file" -M)

    MO_mean=$("$FSLSTATS" "$MO" -k "$mask_file" -M)
    S0_mean=$("$FSLSTATS" "$S0" -k "$mask_file" -M)


    metric_row="$subject_name,$FA_mean,$FA_std,$MD_mean,$MD_std,$AD_mean,$AD_std,$RD_mean,$RD_std,$L1_mean,$L2_mean,$L3_mean,$MO_mean,$S0_mean"

    echo "$metric_row" >> "$csv_out"


    subject_csv_out="$subject_outdir/topup_VDM_dtifit_metrics.csv"

    echo "$CSV_HEADER" > "$subject_csv_out"
    echo "$metric_row" >> "$subject_csv_out"

    processed_dtifit=$((processed_dtifit + 1))
    processed_metrics=$((processed_metrics + 1))


    end_time=$(date +%s.%N)

    elapsed_min=$(awk \
        -v s="$start_time" \
        -v e="$end_time" \
        'BEGIN{printf "%.2f", (e-s)/60}')


    echo "Metrics saved for $subject_name"
    echo "Processing time: $elapsed_min minutes"

done


echo ""
echo "======================================================"
echo "Pipeline finished."
echo "EDDY newly processed:    $processed_eddy"
echo "DTIFIT newly processed:  $processed_dtifit"
echo "Metrics saved:           $processed_metrics"
echo "Skipped:                 $skipped"
echo "CSV saved at:"
echo "$csv_out"
echo "======================================================"


# 1) Run EDDY with the Synb0-DisCo VDMs
# 2) Run DTIFIT on the EDDY outputs
# 3) Calculate DTIFIT metrics and save CSV


# 1) Run EDDY using Synb0 VDMs
# 2) Run DTIFIT
# 3) Calculate DTIFIT metrics


parent_directory="/path/to/your/project_root/results/EDDY/external/MASSIVE/DWI_NIMHspace"

EDDY_mask_directory="/path/to/your/project_root/results/EDDY/external/MASSIVE/masks"

synb0_vdm_directory="/path/to/your/project_root/results/external_inference/MASSIVE/inference_massive/synb0_predictions"

acqp_file="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/acq_param.txt"
eddy_output_root="/path/to/your/project_root/results/EDDY/external/MASSIVE/synb0_VDM_EDDY"

csv_out="$eddy_output_root/synb0_VDM_dtifit_metrics.csv"

SUBJECT_FILTER="${SUBJECT_FILTER:-}"
FORCE="${FORCE:-0}"

voxel_size_y=1.8125
readout_time=0.040356


FSL_BIN="/path/to/your/fsl/bin"

EDDY="$FSL_BIN/eddy_cuda"
DTIFIT="$FSL_BIN/dtifit"
FSLMATHS="$FSL_BIN/fslmaths"
FSLVAL="$FSL_BIN/fslval"
FSLSTATS="$FSL_BIN/fslstats"


mkdir -p "$eddy_output_root"


echo "======================================================"
echo " Synb0-VDM EDDY + DTIFIT + Metrics pipeline"
echo "======================================================"
echo "VDM directory:    $synb0_vdm_directory"
echo "EDDY output root: $eddy_output_root"
echo "CSV output:       $csv_out"
echo "FORCE:            $FORCE"
echo "SUBJECT_FILTER:   ${SUBJECT_FILTER:-none}"
echo "======================================================"
echo ""


for exe in "$EDDY" "$DTIFIT" "$FSLMATHS" "$FSLVAL" "$FSLSTATS"; do

    if [[ ! -x "$exe" ]]; then
        echo "ERROR: Required executable not found:"
        echo "$exe"
        exit 1
    fi

done


if [[ ! -s "$acqp_file" ]]; then

    echo "ERROR: Missing acq_param file:"
    echo "$acqp_file"
    exit 1

fi


shopt -s nullglob

vdm_files=( "$synb0_vdm_directory"/sub_*_synb0_vdm.nii.gz )


if [[ ${#vdm_files[@]} -eq 0 ]]; then

    echo "ERROR: No sub_*_synb0_vdm.nii.gz files found in:"
    echo "$synb0_vdm_directory"
    exit 1

fi


echo ""
echo "Found ${#vdm_files[@]} Synb0 VDM files:"

for f in "${vdm_files[@]}"; do
    echo "  $(basename "$f")"
done

echo ""


CSV_HEADER="subject,FA_mean,FA_std,MD_mean,MD_std,AD_mean,AD_std,RD_mean,RD_std,L1_mean,L2_mean,L3_mean,MO_mean,S0_mean"

echo "$CSV_HEADER" > "$csv_out"


processed_eddy=0
processed_dtifit=0
processed_metrics=0
skipped=0


for vdm_mm in "${vdm_files[@]}"; do

    vdm_name=$(basename "$vdm_mm")


    subject_name="${vdm_name%_synb0_vdm.nii.gz}"

    session_num="${subject_name#sub_}"


    # MASSIVE selected DWI exists only for sessions 1-8

    if ! [[ "$session_num" =~ ^[0-9]+$ ]]; then

        echo "Skip $subject_name: cannot determine MASSIVE session number."
        continue

    fi


    if (( session_num < 1 || session_num > 8 )); then

        echo "Skip $subject_name: no selected b0/b500/b1000 DWI for this session."
        continue

    fi


    SUBJECT_FILTER_NORM="${SUBJECT_FILTER#sub_}"

    if [[ -n "$SUBJECT_FILTER" &&
          "$session_num" != "$SUBJECT_FILTER_NORM" ]]; then

        echo "Skip $subject_name because SUBJECT_FILTER=$SUBJECT_FILTER"
        continue

    fi


    start_time=$(date +%s.%N)


    echo ""
    echo "======================================================"
    echo "Subject:      $subject_name"
    echo "MASSIVE ses:  ses_$session_num"
    echo "Synb0 VDM:    $vdm_mm"
    echo "======================================================"


    subject_directory="$parent_directory/$subject_name"

    dwi_file="$subject_directory/${subject_name}_dwi_NIMH.nii.gz"

    bvecs_file="$subject_directory/${subject_name}_dwi_NIMH.bvec"

    bvals_file="$subject_directory/${subject_name}_dwi_NIMH.bval"

    index_file="$subject_directory/index.txt"

    mask_file="$EDDY_mask_directory/ses_${session_num}_brain_mask_mask.nii.gz"


    echo ""
    echo "Resolved inputs:"
    echo "  DWI:        $dwi_file"
    echo "  bval:       $bvals_file"
    echo "  bvec:       $bvecs_file"
    echo "  index:      $index_file"
    echo "  mask:       $mask_file"
    echo "  Synb0 VDM:  $vdm_mm"
    echo "  acqp:       $acqp_file"


    missing=0

    for f in \
        "$dwi_file" \
        "$bvecs_file" \
        "$bvals_file" \
        "$mask_file" \
        "$index_file" \
        "$acqp_file" \
        "$vdm_mm"
    do

        if [[ ! -s "$f" ]]; then
            echo "  MISSING/EMPTY: $f"
            missing=1
        fi

    done


    if [[ $missing -eq 1 ]]; then

        echo "SKIP $subject_name because required inputs are missing."

        skipped=$((skipped + 1))
        continue

    fi


    dwi_dim4=$("$FSLVAL" "$dwi_file" dim4)

    number_index=$(wc -w < "$index_file")


    echo ""
    echo "DWI volumes:   $dwi_dim4"
    echo "Index entries: $number_index"


    if [[ "$dwi_dim4" -ne "$number_index" ]]; then

        echo "ERROR: index.txt length does not match DWI dim4"
        echo "DWI:   $dwi_file"
        echo "Index: $index_file"

        skipped=$((skipped + 1))
        continue

    fi


    subject_outdir="$eddy_output_root/$subject_name"

    mkdir -p "$subject_outdir"


    eddy_out_base="$subject_outdir/${subject_name}_EDDY"

    eddy_output_file="${eddy_out_base}.nii.gz"

    eddy_rotated_bvecs="${eddy_out_base}.eddy_rotated_bvecs"

    eddy_log_file="$subject_outdir/${subject_name}_EDDY_log.txt"


    vdm_convto_FMhz="$subject_outdir/${subject_name}_synb0_vdm_convto_FMhz.nii.gz"


    if [[ "$FORCE" != "1" &&
          -s "$eddy_output_file" &&
          -s "$eddy_rotated_bvecs" ]]; then

        echo ""
        echo "EDDY already exists. Skipping:"
        echo "$eddy_output_file"

    else

        scale=$(awk \
            -v rt="$readout_time" \
            -v vy="$voxel_size_y" \
            'BEGIN{printf "%.10f", rt*vy}')


        echo ""
        echo "Converting Synb0 VDM(mm) -> field map(Hz)"

        echo "field_Hz = VDM_mm / (readout_time * voxel_size_y)"

        echo "readout_time = $readout_time"

        echo "voxel_size_y = $voxel_size_y"

        echo "scale = $scale"


        "$FSLMATHS" \
            "$vdm_mm" \
            -div "$scale" \
            "$vdm_convto_FMhz"


        if [[ ! -s "$vdm_convto_FMhz" ]]; then

            echo "SKIP $subject_name: VDM-to-Hz conversion failed."

            skipped=$((skipped + 1))
            continue

        fi


        dim4=$("$FSLVAL" "$vdm_convto_FMhz" dim4 2>/dev/null || echo 1)


        if [[ "${dim4:-1}" -gt 1 ]]; then

            echo "SKIP $subject_name:"
            echo "field map is 4D with dim4=$dim4."

            skipped=$((skipped + 1))
            continue

        fi

        # EDDY wants --field without .nii/.nii.gz

        FIELD_NOEXT="$vdm_convto_FMhz"

        FIELD_NOEXT="${FIELD_NOEXT%.gz}"

        FIELD_NOEXT="${FIELD_NOEXT%.nii}"


        echo ""
        echo "Running EDDY..."
        echo "Field:       $FIELD_NOEXT"
        echo "Output base: $eddy_out_base"
        echo "Log:         $eddy_log_file"


        "$EDDY" -v \
            --imain="$dwi_file" \
            --mask="$mask_file" \
            --index="$index_file" \
            --acqp="$acqp_file" \
            --bvecs="$bvecs_file" \
            --bvals="$bvals_file" \
            --niter=8 \
            --fwhm=10,8,4,2,0,0,0,0 \
            --repol \
            --mporder=0 \
            --field="$FIELD_NOEXT" \
            --flm=quadratic \
            --out="$eddy_out_base" \
            > "$eddy_log_file" 2>&1


        if [[ $? -ne 0 ]]; then

            echo "EDDY FAILED for $subject_name"

            echo "Last log lines:"

            tail -n 120 "$eddy_log_file" || true

            skipped=$((skipped + 1))
            continue

        fi


        if [[ -s "$eddy_output_file" &&
              -s "$eddy_rotated_bvecs" ]]; then

            echo "EDDY OK:"
            echo "$eddy_output_file"

            processed_eddy=$((processed_eddy + 1))

        else

            echo "EDDY finished but expected outputs are missing."

            echo "Expected:"
            echo "$eddy_output_file"
            echo "$eddy_rotated_bvecs"

            tail -n 120 "$eddy_log_file" || true

            skipped=$((skipped + 1))
            continue

        fi

    fi


    # Step 2: DTIFIT

    dtifit_out_base="$subject_outdir/${subject_name}_DTIFIT"

    dtifit_log_file="$subject_outdir/${subject_name}_DTIFIT_log.txt"


    FA="${dtifit_out_base}_FA.nii.gz"

    MD="${dtifit_out_base}_MD.nii.gz"

    L1="${dtifit_out_base}_L1.nii.gz"

    L2="${dtifit_out_base}_L2.nii.gz"

    L3="${dtifit_out_base}_L3.nii.gz"

    MO="${dtifit_out_base}_MO.nii.gz"

    S0="${dtifit_out_base}_S0.nii.gz"

    AD="${dtifit_out_base}_AD.nii.gz"

    RD="${dtifit_out_base}_RD.nii.gz"


    if [[ "$FORCE" != "1" &&
          -s "$FA" &&
          -s "$MD" &&
          -s "$L1" &&
          -s "$L2" &&
          -s "$L3" ]]; then

        echo ""
        echo "DTIFIT already exists. Skipping:"
        echo "$FA"

    else

        echo ""
        echo "Running DTIFIT..."

        echo "Input EDDY:    $eddy_output_file"

        echo "Rotated bvecs: $eddy_rotated_bvecs"

        echo "Output base:   $dtifit_out_base"


        "$DTIFIT" \
            -k "$eddy_output_file" \
            -o "$dtifit_out_base" \
            -m "$mask_file" \
            -r "$eddy_rotated_bvecs" \
            -b "$bvals_file" \
            --save_tensor \
            > "$dtifit_log_file" 2>&1


        if [[ $? -ne 0 ]]; then

            echo "DTIFIT FAILED for $subject_name"

            tail -n 80 "$dtifit_log_file" || true

            skipped=$((skipped + 1))
            continue

        fi


        if [[ -s "$FA" &&
              -s "$MD" &&
              -s "$L1" &&
              -s "$L2" &&
              -s "$L3" ]]; then

            echo "DTIFIT OK:"
            echo "$FA"

            processed_dtifit=$((processed_dtifit + 1))

        else

            echo "DTIFIT finished but outputs are missing."

            tail -n 80 "$dtifit_log_file" || true

            skipped=$((skipped + 1))
            continue

        fi

    fi


    # Step 3: AD and RD

    if [[ "$FORCE" == "1" || ! -s "$AD" ]]; then

        echo "Creating AD = L1"

        "$FSLMATHS" "$L1" -mul 1 "$AD"

    fi


    if [[ "$FORCE" == "1" || ! -s "$RD" ]]; then

        echo "Creating RD = (L2 + L3) / 2"

        "$FSLMATHS" \
            "$L2" \
            -add "$L3" \
            -div 2 \
            "$RD"

    fi


    # Step 4: Metrics

    echo ""
    echo "Calculating metrics..."


    missing_metrics=0

    for f in \
        "$FA" \
        "$MD" \
        "$AD" \
        "$RD" \
        "$L1" \
        "$L2" \
        "$L3" \
        "$MO" \
        "$S0" \
        "$mask_file"
    do

        if [[ ! -s "$f" ]]; then

            echo "Missing metric input: $f"

            missing_metrics=1

        fi

    done


    if [[ $missing_metrics -eq 1 ]]; then

        echo "SKIP metrics for $subject_name."

        skipped=$((skipped + 1))
        continue

    fi


    FA_mean=$("$FSLSTATS" "$FA" -k "$mask_file" -M)

    FA_std=$("$FSLSTATS" "$FA" -k "$mask_file" -S)


    MD_mean=$("$FSLSTATS" "$MD" -k "$mask_file" -M)

    MD_std=$("$FSLSTATS" "$MD" -k "$mask_file" -S)


    AD_mean=$("$FSLSTATS" "$AD" -k "$mask_file" -M)

    AD_std=$("$FSLSTATS" "$AD" -k "$mask_file" -S)


    RD_mean=$("$FSLSTATS" "$RD" -k "$mask_file" -M)

    RD_std=$("$FSLSTATS" "$RD" -k "$mask_file" -S)


    L1_mean=$("$FSLSTATS" "$L1" -k "$mask_file" -M)

    L2_mean=$("$FSLSTATS" "$L2" -k "$mask_file" -M)

    L3_mean=$("$FSLSTATS" "$L3" -k "$mask_file" -M)


    MO_mean=$("$FSLSTATS" "$MO" -k "$mask_file" -M)

    S0_mean=$("$FSLSTATS" "$S0" -k "$mask_file" -M)


    metric_row="$subject_name,$FA_mean,$FA_std,$MD_mean,$MD_std,$AD_mean,$AD_std,$RD_mean,$RD_std,$L1_mean,$L2_mean,$L3_mean,$MO_mean,$S0_mean"


    echo "$metric_row" >> "$csv_out"


    subject_csv_out="$subject_outdir/synb0_VDM_dtifit_metrics.csv"

    echo "$CSV_HEADER" > "$subject_csv_out"

    echo "$metric_row" >> "$subject_csv_out"


    processed_metrics=$((processed_metrics + 1))


    end_time=$(date +%s.%N)

    elapsed_min=$(awk \
        -v s="$start_time" \
        -v e="$end_time" \
        'BEGIN{printf "%.2f", (e-s)/60}')


    echo ""
    echo "Metrics saved for $subject_name"

    echo "Subject CSV: $subject_csv_out"

    echo "Processing time: $elapsed_min minutes"

done


echo ""
echo "======================================================"
echo "Pipeline finished."
echo "EDDY newly processed:    $processed_eddy"
echo "DTIFIT newly processed:  $processed_dtifit"
echo "Metrics saved:           $processed_metrics"
echo "Skipped:                 $skipped"
echo "Global CSV:"
echo "$csv_out"
echo "======================================================"
