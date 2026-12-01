#!/usr/bin/env bash


# CS-DSI TOPUP preparation on the NIMH reference grid.
# Extract the effective PA b0 from the DWI file. Source phase-encoding labels
# differ from the effective distortion direction; the 92-volume DWI uses its
# first two volumes as b0 based on the accompanying b-values/b-vectors.

parent_directory=/path/to/your/raw_data/ds004737
output_directory=/path/to/your/project_root/external_data/CS-DSI/TOPUP/TOPUP_FM/fslroi/PA

mkdir -p "$output_directory"

for subject_directory in "$parent_directory"/sub-*; do
    subject_name=$(basename "$subject_directory")

    dwi_file="$subject_directory/ses-1/dwi/${subject_name}_ses-1_acq-HASC92_dwi.nii.gz"

    if [ -e "$dwi_file" ]; then
        fslroi "$dwi_file" "$output_directory/${subject_name}_PA.nii.gz" 0 1
    else
        echo "DWI file not found: $dwi_file"
    fi
done


# Resample the PA b0 to the NIMH grid with FLIRT


b0_NIMH_reference=/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/b0_masked/AP_sub-REFERENCE_SUBJECT_ID_b0_masked.nii.gz
b0_CSDSI_input=/path/to/your/project_root/external_data/CS-DSI/TOPUP/TOPUP_FM/fslroi/PA
b0_CSDSI_output=/path/to/your/project_root/external_data/CS-DSI/TOPUP/TOPUP_FM/fslroi/PA_NIMHspace 

mkdir -p "$b0_CSDSI_output"

for b0_CSDSI in "$b0_CSDSI_input"/sub-*_PA.nii.gz; do
    subject_name=$(basename "$b0_CSDSI" _PA.nii.gz)

    if [ -e "$b0_CSDSI" ]; then
        flirt -in "$b0_CSDSI" \
              -ref "$b0_NIMH_reference" \
              -out "$b0_CSDSI_output/${subject_name}_PA_NIMHspace.nii.gz" \
              -applyxfm
    else
        echo "b0_CSDSI file not found: $b0_CSDSI"
    fi
done


# Extract the effective AP b0 from the source-labelled PA fmap file.
# AP b0: the fmap file sub-*_ses-1_dir-PA_epi.nii.gz has eight volumes; the first seven are b0 volumes (see the bval/bvec files).

parent_directory=/path/to/your/raw_data/ds004737
output_directory=/path/to/your/project_root/external_data/CS-DSI/TOPUP/TOPUP_FM/fslroi/AP

mkdir -p "$output_directory"

for subject_directory in "$parent_directory"/sub-*; do
    subject_name=$(basename "$subject_directory")

    dwi_file="$subject_directory/ses-1/fmap/${subject_name}_ses-1_dir-PA_epi.nii.gz"

    if [ -e "$dwi_file" ]; then
        fslroi "$dwi_file" "$output_directory/${subject_name}_AP.nii.gz" 0 1
    else
        echo "DWI file not found: $dwi_file"
    fi
done


# Resample the AP b0 to the NIMH grid with FLIRT


b0_NIMH_reference=/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/b0_masked/AP_sub-REFERENCE_SUBJECT_ID_b0_masked.nii.gz
b0_CSDSI_input=/path/to/your/project_root/external_data/CS-DSI/TOPUP/TOPUP_FM/fslroi/AP
b0_CSDSI_output=/path/to/your/project_root/external_data/CS-DSI/TOPUP/TOPUP_FM/fslroi/AP_NIMHspace 

mkdir -p "$b0_CSDSI_output"

for b0_CSDSI in "$b0_CSDSI_input"/sub-*_AP.nii.gz; do
    subject_name=$(basename "$b0_CSDSI" _AP.nii.gz)

    if [ -e "$b0_CSDSI" ]; then
        flirt -in "$b0_CSDSI" \
              -ref "$b0_NIMH_reference" \
              -out "$b0_CSDSI_output/${subject_name}_AP_NIMHspace.nii.gz" \
              -applyxfm
    else
        echo "b0_CSDSI file not found: $b0_CSDSI"
    fi
done


parent_directory=/path/to/your/project_root/external_data/CS-DSI/TOPUP/TOPUP_FM/fslroi
output_directory=/path/to/your/project_root/external_data/CS-DSI/TOPUP/TOPUP_FM/fslmerge/AP_PA_NIMHspace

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

echo "---End processing subjects---"


data_directory=/path/to/your/project_root/external_data/CS-DSI/TOPUP/TOPUP_FM/fslmerge/AP_PA_NIMHspace
output_directory=/path/to/your/project_root/external_data/CS-DSI/TOPUP/TOPUP_FM/TOPUP_RESULTS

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

echo "---End processing subjects---"


