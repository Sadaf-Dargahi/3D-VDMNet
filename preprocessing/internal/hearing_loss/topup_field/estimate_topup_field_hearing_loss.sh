#!/usr/bin/env bash

# TOPUP reference fields for Hearing Loss
# AP and PA labels are reversed. The `pa-sbref` source is used as the AP b0;
# select 90 acquisitions according to the study sampling procedure.


# 1) Extract the effective PA b0 with fslroi from sub-*_ses-01_dir-AP_dwi.nii.gz (labelled AP in the source data)

parent_directory=/path/to/your/raw_data/ds005026
output_directory=/path/to/your/project_root/train_data/hearingloss/TOPUP/TOPUP_FM/fslroi/PA

mkdir -p "$output_directory"

valid_subjects=()

for subject_directory in "$parent_directory"/sub-*; do
    subject_name=$(basename "$subject_directory")
    dwi_file="$subject_directory/ses-01/dwi/${subject_name}_ses-01_dir-AP_dwi.nii.gz"

    if [ -e "$dwi_file" ]; then
        valid_subjects+=("$subject_directory")
    fi
done

echo "Total subjects with ses-01 DWI file: ${#valid_subjects[@]}"

if [ ${#valid_subjects[@]} -lt 90 ]; then
    echo "Warning: Only ${#valid_subjects[@]} valid subjects found, processing all of them."
    selected_subjects=("${valid_subjects[@]}")
else
    selected_subjects=($(printf "%s\n" "${valid_subjects[@]}" | shuf -n 90))
fi

echo "Processing ${#selected_subjects[@]} subjects..."

for subject_directory in "${selected_subjects[@]}"; do
    subject_name=$(basename "$subject_directory")
    dwi_file="$subject_directory/ses-01/dwi/${subject_name}_ses-01_dir-AP_dwi.nii.gz"

    echo "Processing: $subject_name"
    fslroi "$dwi_file" "$output_directory/${subject_name}_PA.nii.gz" 0 1
done

echo "Done. Processed ${#selected_subjects[@]} subjects."


# Resample the PA b0 to the NIMH grid with FLIRT


b0_NIMH_reference=/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/b0_masked/AP_sub-REFERENCE_SUBJECT_ID_b0_masked.nii.gz
b0_hearingloss_input=/path/to/your/project_root/train_data/hearingloss/TOPUP/TOPUP_FM/fslroi/PA
b0_hearingloss_output=/path/to/your/project_root/train_data/hearingloss/TOPUP/TOPUP_FM/fslroi/PA_NIMHspace 

mkdir -p "$b0_hearingloss_output"

for b0_hearingloss in "$b0_hearingloss_input"/sub-*_PA.nii.gz; do
    subject_name=$(basename "$b0_hearingloss" _PA.nii.gz)

    if [ -e "$b0_hearingloss" ]; then
        flirt -in "$b0_hearingloss" \
              -ref "$b0_NIMH_reference" \
              -out "$b0_hearingloss_output/${subject_name}_PA_NIMHspace.nii.gz" \
              -applyxfm
    else
        echo "b0_hearingloss file not found: $b0_hearingloss"
    fi
done


# Extract the AP b0 (labelled PA in the source data; already extracted),
# Resample to the NIMH grid
# Resample the AP b0 to the NIMH grid with FLIRT


b0_NIMH_reference=/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/b0_masked/AP_sub-REFERENCE_SUBJECT_ID_b0_masked.nii.gz
b0_hearingloss_input=/path/to/your/raw_data/ds005026
b0_hearingloss_output=/path/to/your/project_root/train_data/hearingloss/TOPUP/TOPUP_FM/fslroi/AP_NIMHspace

mkdir -p "$b0_hearingloss_output"

for b0_hearingloss in "$b0_hearingloss_input"/sub-*; do
    [ -d "$b0_hearingloss" ] || continue

    subject_name=$(basename "$b0_hearingloss")
    dwi_file="$b0_hearingloss/ses-01/dwi/${subject_name}_ses-01_dir-PA_sbref.nii.gz"

    if [ -f "$dwi_file" ]; then
        echo "Processing $subject_name"
        flirt -in "$dwi_file" \
              -ref "$b0_NIMH_reference" \
              -out "$b0_hearingloss_output/${subject_name}_AP_NIMHspace.nii.gz" \
              -applyxfm
    else
        echo "DWI file not found for $subject_name: $dwi_file"
    fi

done

# 2) Merge AP and PA with fslmerge, AP first, then PA

parent_directory=/path/to/your/project_root/train_data/hearingloss/TOPUP/TOPUP_FM/fslroi
output_directory=/path/to/your/project_root/train_data/hearingloss/TOPUP/TOPUP_FM/fslmerge/AP_PA_NIMHspace

mkdir -p "$output_directory"

for ap_file in "$parent_directory/AP_NIMHspace/"*; do
    subject_name=$(basename "$ap_file" | sed -E 's/sub-([A-Z0-9]+)_AP_NIMHspace\.nii\.gz/\1/')

    pa_file="$parent_directory/PA_NIMHspace/sub-${subject_name}_PA_NIMHspace.nii.gz"

    if [ -e "$pa_file" ]; then
        echo "Subject: $subject_name"

        fslmerge -t "$output_directory/sub-${subject_name}_AP_PA_NIMHspace.nii.gz" "$ap_file" "$pa_file"
    else
        echo "AP or PA file not found for $subject_name"
    fi
done

echo "Stage completed."


# 3) Run TOPUP


data_directory=/path/to/your/project_root/train_data/hearingloss/TOPUP/TOPUP_FM/fslmerge/AP_PA_NIMHspace
output_directory=/path/to/your/project_root/train_data/hearingloss/TOPUP/TOPUP_FM/TOPUP_RESULTS

mkdir -p "$output_directory"

acq_param_file="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)/configs/topup/acq_params_reverse_pe.txt"
config_file="b02b0.cnf"

subject_files=( "$data_directory"/*_AP_PA_NIMHspace.nii.gz )
total_files=${#subject_files[@]}

echo "Found $total_files subject files."
echo "Will process all of them (100%)."
echo "-------------------------------------------"

count=0

for subject_file in "${subject_files[@]}"; do
    ((count++))

    subject_id=$(basename "$subject_file" | sed -E 's/([A-Za-z0-9]+)_AP_PA_NIMHspace\.nii\.gz/\1/')

    echo "Processing Subject: $subject_id ($count of $total_files)"

    subject_dir="$output_directory/${subject_id}_topup"
    mkdir -p "$subject_dir"

    start_time=$(date +%s)

    topup \
      --imain="$subject_file" \
      --datain="$acq_param_file" \
      --config="$config_file" \
      --out="${subject_dir}/topup_FM_coef" \
      --fout="${subject_dir}/topup_FM_Hz" \
      --iout="${subject_dir}/topup_b0_corrected" \
      --verbose

    end_time=$(date +%s)
    runtime=$((end_time - start_time))

    echo "Topup completed for subject: $subject_id"
    echo "Time taken: ${runtime} seconds"
    echo "-------------------------------------------"
done

echo "Stage completed."


