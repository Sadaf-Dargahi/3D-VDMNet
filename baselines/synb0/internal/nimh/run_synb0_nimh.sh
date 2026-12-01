#!/usr/bin/env bash
# Synb0-DisCo input preparation and execution for NIMH-HV.
# Configure the paths and the FreeSurfer license before running individual stages.
# Workflow implementation: Sedigheh Dargahi.

# 1) Extract the distorted b0 (first volume of the flipped DWI)

parent_directory=/path/to/your/raw_data/NIMH
output_directory=/path/to/your/project_root/train_data/NIMH/synb0/INPUTS

for subject_directory in "$parent_directory"/sub-*; do
    subject_name=$(basename "$subject_directory")
    dwi_file="${subject_directory}/ses-01/dwi/${subject_name}_ses-01_dir-flipped_dwi.nii.gz"

    if [ -f "$dwi_file" ]; then
        mkdir -p "${output_directory}/${subject_name}"
        fslroi "$dwi_file" "${output_directory}/${subject_name}/b0.nii.gz" 0 1
        echo "Extracted b0 => ${output_directory}/${subject_name}/b0.nii.gz"
    else
        echo "DWI file not found for $subject_name: $dwi_file"
    fi
done

echo "Stage completed."

# 2) Copy the T1 images

input_dir=/path/to/your/raw_data/NIMH
output_base_dir=/path/to/your/project_root/train_data/NIMH/synb0/INPUTS

for anat_dir in "$input_dir"/sub-*/ses-01/anat; do
    [ -d "$anat_dir" ] || continue
    subject_folder=$(basename "$(dirname "$(dirname "$anat_dir")")")

    t1_file=$(find "$anat_dir" -maxdepth 1 -type f -name "*rec-SCIC_T1w.nii.gz")
    if [ -z "$t1_file" ]; then
        echo "No T1 image found for subject $subject_folder in $anat_dir"
        continue
    fi

    output_dir="$output_base_dir/$subject_folder"
    mkdir -p "$output_dir"
    cp "$t1_file" "$output_dir/T1.nii.gz"
    echo "Copied T1 file to: $output_dir/T1.nii.gz"
done

echo "Stage completed."

# 3) Remove subjects without a usable TOPUP reference
# Subjects without an unflipped DWI, without a matching AP/PA pair, or with a
# failed TOPUP run (reported by preprocessing/internal/nimh/topup_field/
# estimate_topup_field_nimh.sh) are excluded. List them one per line
# (e.g. sub-<subject_id>) in EXCLUDED_SUBJECTS_FILE.

output_base_dir=/path/to/your/project_root/train_data/NIMH/synb0/INPUTS
EXCLUDED_SUBJECTS_FILE=/path/to/your/nimh_excluded_subjects.txt

if [ -f "$EXCLUDED_SUBJECTS_FILE" ]; then
    while read -r subject_name; do
        [ -n "$subject_name" ] || continue
        subject_path="$output_base_dir/$subject_name"
        if [ -d "$subject_path" ]; then
            echo "Removing directory: $subject_path"
            rm -rf "$subject_path"
        else
            echo "Directory not found (skipping): $subject_path"
        fi
    done < "$EXCLUDED_SUBJECTS_FILE"
else
    echo "EXCLUDED_SUBJECTS_FILE not found: $EXCLUDED_SUBJECTS_FILE"
fi

echo "Stage completed."

# 4) Run Synb0-DisCo
# `--notopup` defers TOPUP to stage 6; omit `--stripped` so the container
# performs T1 skull stripping.

INPUTS=/path/to/your/project_root/train_data/NIMH/synb0/INPUTS
OUTPUTS=/path/to/your/project_root/train_data/NIMH/synb0/OUTPUTS
FREESURFER_LICENSE=/path/to/your/freesurfer/license.txt

for subject_directory in "$INPUTS"/sub-*; do
    [ -d "$subject_directory" ] || continue
    subject_name=$(basename "$subject_directory")
    mkdir -p "${OUTPUTS}/${subject_name}"

    docker run --rm \
      -v "$INPUTS/${subject_name}:/INPUTS" \
      -v "$OUTPUTS/${subject_name}:/OUTPUTS" \
      -v "$FREESURFER_LICENSE:/extra/freesurfer/license.txt" \
      --user "$(id -u)":"$(id -g)" \
      leonyichencai/synb0-disco:v3.1 \
      --t1 /INPUTS/T1.nii.gz \
      --b0 /INPUTS/b0.nii.gz \
      --notopup

    echo "Done processing $subject_name"
done

echo "Stage completed."

# 5) Merge the smoothed distorted b0 (b0_d_smooth) and the synthetic undistorted b0 (b0_u)

OUTPUTS=/path/to/your/project_root/train_data/NIMH/synb0/OUTPUTS

for subject_directory in "$OUTPUTS"/sub-*; do
    [ -d "$subject_directory" ] || continue
    subject_name=$(basename "$subject_directory")

    b0_distorted="$subject_directory/b0_d_smooth.nii.gz"
    b0_synthetic="$subject_directory/b0_u.nii.gz"
    b0_all_output="$subject_directory/b0_all.nii.gz"

    if [ -f "$b0_distorted" ] && [ -f "$b0_synthetic" ]; then
        fslmerge -t "$b0_all_output" "$b0_distorted" "$b0_synthetic"
        echo "Stacked b0_d_smooth.nii.gz and b0_u.nii.gz into $b0_all_output"
    else
        echo "Missing one or both B0 files for $subject_name. Skipping..."
    fi
done

echo "Stage completed."

# 6) Run TOPUP on the merged distorted and synthetic b0
# The distorted b0 is listed first and the synthetic undistorted b0 second
# (total readout time 0).

b0_all_file=/path/to/your/project_root/train_data/NIMH/synb0/OUTPUTS
acq_params_file="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)/configs/topup/acq_params_synb0.txt"
topup_output_dir=/path/to/your/project_root/train_data/NIMH/synb0/Synb0_TOPUP_FM

if [ ! -f "$acq_params_file" ]; then
    echo "ERROR: acquisition-parameter file not found: $acq_params_file"
    exit 1
fi

for subject_directory in "$b0_all_file"/sub-*; do
    [ -d "$subject_directory" ] || continue
    subject_name=$(basename "$subject_directory")

    b0_all_path="$subject_directory/b0_all.nii.gz"
    subject_topup_dir="$topup_output_dir/$subject_name"
    mkdir -p "$subject_topup_dir"

    if [ -f "$b0_all_path" ]; then
        topup --imain="$b0_all_path" \
              --datain="$acq_params_file" \
              --config=b02b0.cnf \
              --out="$subject_topup_dir/synb0_topup_FM_coef" \
              --fout="$subject_topup_dir/synb0_topup_FM_Hz" \
              --iout="$subject_topup_dir/synb0_topup_b0_corrected" \
              --verbose
        echo "TOPUP applied successfully to $b0_all_path"
    else
        echo "b0_all.nii.gz not found for $subject_name. Skipping..."
    fi
done

echo "Stage completed."
