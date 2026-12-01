#!/usr/bin/env bash

# TOPUP reference fields for QTAB
# AP and PA labels are reversed; ses-2 run-01 is used and 90 acquisitions are randomly selected


# Extract the PA b0 with fslroi (labelled AP in the source data; PA relative to the NIMH convention)
# AP and PA labels are reversed; ses-2 run-01 is used and 90 acquisitions are randomly selected

parent_directory=/path/to/your/raw_data/ds004146
output_directory=/path/to/your/project_root/train_data/twins/TOPUP/TOPUP_FM/fslroi/PA

mkdir -p "$output_directory"

valid_subjects=()

for subject_directory in "$parent_directory"/sub-*; do
    subject_name=$(basename "$subject_directory")
    dwi_file="$subject_directory/ses-02/dwi/${subject_name}_ses-02_dir-AP_run-01_dwi.nii.gz"

    if [ -e "$dwi_file" ]; then
        valid_subjects+=("$subject_directory")
    fi
done

echo "Total subjects with ses-02 DWI file: ${#valid_subjects[@]}"

if [ ${#valid_subjects[@]} -lt 90 ]; then
    echo "Warning: Only ${#valid_subjects[@]} valid subjects found, processing all of them."
    selected_subjects=("${valid_subjects[@]}")
else
    selected_subjects=($(printf "%s\n" "${valid_subjects[@]}" | shuf -n 90))
fi

echo "Processing ${#selected_subjects[@]} subjects..."

for subject_directory in "${selected_subjects[@]}"; do
    subject_name=$(basename "$subject_directory")
    dwi_file="$subject_directory/ses-02/dwi/${subject_name}_ses-02_dir-AP_run-01_dwi.nii.gz"

    echo "Processing: $subject_name"
    fslroi "$dwi_file" "$output_directory/${subject_name}_PA.nii.gz" 0 1
done

echo "Done. Processed ${#selected_subjects[@]} subjects."


# Resample the PA b0 to the NIMH grid with FLIRT


b0_NIMH_reference=/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/b0_masked/AP_sub-REFERENCE_SUBJECT_ID_b0_masked.nii.gz
b0_twins_input=/path/to/your/project_root/train_data/twins/TOPUP/TOPUP_FM/fslroi/PA
b0_twins_output=/path/to/your/project_root/train_data/twins/TOPUP/TOPUP_FM/fslroi/PA_NIMHspace 

mkdir -p "$b0_twins_output"

for b0_twins in "$b0_twins_input"/sub-*_PA.nii.gz; do
    subject_name=$(basename "$b0_twins" _PA.nii.gz)

    if [ -e "$b0_twins" ]; then
        flirt -in "$b0_twins" \
              -ref "$b0_NIMH_reference" \
              -out "$b0_twins_output/${subject_name}_PA_NIMHspace.nii.gz" \
              -applyxfm
    else
        echo "b0_twins file not found: $b0_twins"
    fi
done


# Extract the AP b0 with fslroi (labelled PA in the source data)

parent_directory=/path/to/your/raw_data/ds004146
pa_output_directory=/path/to/your/project_root/train_data/twins/TOPUP/TOPUP_FM/fslroi/PA
output_directory=/path/to/your/project_root/train_data/twins/TOPUP/TOPUP_FM/fslroi/AP

mkdir -p "$output_directory"

echo "Reading selected subjects from PA output directory"

for pa_file in "$pa_output_directory"/*_PA.nii.gz; do
    subject_name=$(basename "$pa_file" _PA.nii.gz)

    dwi_file="$parent_directory/$subject_name/ses-02/dwi/${subject_name}_ses-02_dir-PA_run-01_dwi.nii.gz"

    if [ -e "$dwi_file" ]; then
        echo "Processing: $subject_name"
        fslroi "$dwi_file" "$output_directory/${subject_name}_AP.nii.gz" 0 1
    else
        echo "DWI file not found: $dwi_file"
    fi
done

echo "Done."

# Resample the AP b0 to the NIMH grid with FLIRT


b0_NIMH_reference=/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/b0_masked/AP_sub-REFERENCE_SUBJECT_ID_b0_masked.nii.gz
b0_twins_input=/path/to/your/project_root/train_data/twins/TOPUP/TOPUP_FM/fslroi/AP
b0_twins_output=/path/to/your/project_root/train_data/twins/TOPUP/TOPUP_FM/fslroi/AP_NIMHspace 

mkdir -p "$b0_twins_output"

for b0_twins in "$b0_twins_input"/sub-*_AP.nii.gz; do
    subject_name=$(basename "$b0_twins" _AP.nii.gz)

    if [ -e "$b0_twins" ]; then
        flirt -in "$b0_twins" \
              -ref "$b0_NIMH_reference" \
              -out "$b0_twins_output/${subject_name}_AP_NIMHspace.nii.gz" \
              -applyxfm
    else
        echo "b0_twins file not found: $b0_twins"
    fi
done

# Merge AP and PA with fslmerge, AP first, then PA

parent_directory=/path/to/your/project_root/train_data/twins/TOPUP/TOPUP_FM/fslroi
output_directory=/path/to/your/project_root/train_data/twins/TOPUP/TOPUP_FM/fslmerge/AP_PA_NIMHspace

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


data_directory=/path/to/your/project_root/train_data/twins/TOPUP/TOPUP_FM/fslmerge/AP_PA_NIMHspace
output_directory=/path/to/your/project_root/train_data/twins/TOPUP/TOPUP_FM/TOPUP_RESULTS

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


