#!/usr/bin/env bash
# NIMH-HV TOPUP reference workflow.
# Extract reversed-PE b0 images, identify matched pairs, merge them, estimate
# TOPUP fields, and apply TOPUP. Configure the paths before running the ordered
# sections.

# 1. Extract the first unflipped (PA-labelled) b0 volume

parent_directory="/path/to/your/raw_data/NIMH"
output_directory="/path/to/your/project_root/train_data/NIMH/TOPUP/TOPUP_FM/fslroi/PA"

# Create this directory before extraction if it does not already exist.

for subject_directory in "$parent_directory"/sub-*; do
    subject_name=$(basename "$subject_directory")
    dwi_file="$subject_directory/ses-01/dwi/${subject_name}_ses-01_dir-unflipped_dwi.nii.gz"

    if [ -e "$dwi_file" ]; then
        fslroi "$dwi_file" "$output_directory/${subject_name}_PA.nii.gz" 0 1
    else
        echo "DWI file not found: $dwi_file"
    fi
done


# 2. Extract the first flipped (AP-labelled) b0 volume

parent_directory="/path/to/your/raw_data/NIMH"
output_directory="/path/to/your/project_root/train_data/NIMH/TOPUP/TOPUP_FM/fslroi/AP"

# Create this directory before extraction if it does not already exist.

for subject_directory in "$parent_directory"/sub-*; do
    subject_name=$(basename "$subject_directory")
    dwi_file="$subject_directory/ses-01/dwi/${subject_name}_ses-01_dir-flipped_dwi.nii.gz"

    if [ -e "$dwi_file" ]; then
        fslroi "$dwi_file" "$output_directory/${subject_name}_AP.nii.gz" 0 1
    else
        echo "DWI file not found: $dwi_file"
    fi
done


# 3. Report unmatched AP/PA files

ap_directory="/path/to/your/project_root/train_data/NIMH/TOPUP/TOPUP_FM/fslroi/AP"
pa_directory="/path/to/your/project_root/train_data/NIMH/TOPUP/TOPUP_FM/fslroi/PA"

for ap_file in "$ap_directory"/*.nii.gz; do
    ap_subject_id=$(basename "$ap_file" | sed -E 's/sub-([A-Z0-9]+)_.*\.nii\.gz/\1/')
    pa_file="$pa_directory/sub-${ap_subject_id}_PA.nii.gz"
    if [ ! -e "$pa_file" ]; then
        echo "Unmatched AP file: $ap_file"
        # Unmatched files are reported without automatic deletion.
    fi
done

for pa_file in "$pa_directory"/*.nii.gz; do
    pa_subject_id=$(basename "$pa_file" | sed -E 's/sub-([A-Z0-9]+)_.*\.nii\.gz/\1/')
    ap_file="$ap_directory/sub-${pa_subject_id}_AP.nii.gz"
    if [ ! -e "$ap_file" ]; then
        echo "Unmatched PA file: $pa_file"
        # Unmatched files are reported without automatic deletion.
    fi
done

# Review the reported pairs before merging.

# 4. Merge each matched AP/PA pair

parent_directory="/path/to/your/project_root/train_data/NIMH/TOPUP/TOPUP_FM/fslroi"
output_directory="/path/to/your/project_root/train_data/NIMH/TOPUP/TOPUP_FM/fslmerge/AP_PA"

mkdir -p "$output_directory"

for ap_file in "$parent_directory/AP/"*; do
    subject_name=$(basename "$ap_file" | sed -E 's/sub-([A-Z0-9]+)_AP\.nii\.gz/\1/')
    pa_file="$parent_directory/PA/sub-${subject_name}_PA.nii.gz"

    if [ -e "$pa_file" ]; then
        echo "Subject: $subject_name"
        fslmerge -t "$output_directory/${subject_name}_AP_PA.nii.gz" "$ap_file" "$pa_file"
    else
        echo "AP or PA file not found for $subject_name"
    fi
done

# 5. Estimate the TOPUP field

data_directory="/path/to/your/project_root/train_data/NIMH/TOPUP/TOPUP_FM/fslmerge/AP_PA"
output_directory="/path/to/your/project_root/train_data/NIMH/TOPUP/TOPUP_FM/topupresults/topup_out_coef_FM"
foutput_directory="/path/to/your/project_root/train_data/NIMH/TOPUP/TOPUP_FM/topupresults/topup_fout_FM"
acq_param_file="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)/configs/topup/acq_params_reverse_pe.txt"
config_file="b02b0.cnf"

for subject_file in "$data_directory"/*_AP_PA.nii.gz; do
    subject_id=$(basename "$subject_file" | sed -E 's/([A-Z0-9]+)_AP_PA\.nii\.gz/\1/')
    input_file="$subject_file"
    output_file="$output_directory/${subject_id}_AP_PA_topup_out"
    foutput_file="$foutput_directory/${subject_id}_AP_PA_topup_fout"

    topup --imain="$input_file" --datain="$acq_param_file" --config="$config_file" --out="$output_file" --fout="$foutput_file"
    echo "TOPUP completed for subject: $subject_id"
done


# 6. Apply TOPUP to the flipped DWI

parent_directory="/path/to/your/raw_data/NIMH"
output_directory="/path/to/your/project_root/train_data/NIMH/TOPUP/applytopup/AP_corrected"
applytopup_acq_file="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)/configs/topup/acq_params_reverse_pe.txt"
topup_directory="/path/to/your/project_root/train_data/NIMH/TOPUP/TOPUP_FM/topupresults/topup_out_coef_FM"

mkdir -p "$output_directory"

for subject_directory in "$parent_directory"/sub-*; do
    subject_name=$(basename "$subject_directory")
    subject_part=$(echo "$subject_name" | sed 's/^sub-//')
    dwi_file="$subject_directory/ses-01/dwi/${subject_name}_ses-01_dir-flipped_dwi.nii.gz"
    topup_file="$topup_directory/${subject_part}_AP_PA_topup_out"
    output_file="$output_directory/${subject_name}_AP_Cor.nii.gz"

    echo "Checking files for subject: $subject_name"
    echo "DWI file path: $dwi_file"
    echo "TOPUP file path: $topup_file"

    if [ -e "$dwi_file" ] && [ -e "${topup_file}_fieldcoef.nii.gz" ]; then
        applytopup --imain="$dwi_file" --inindex=1 --datain="$applytopup_acq_file" --topup="$topup_file" --method=jac --out="$output_file"
        echo "applytopup applied for subject: $subject_name"
    elif [ ! -e "$dwi_file" ]; then
        echo "DWI file not found for subject: $subject_name"
    else
        echo "TOPUP file not found for subject: $subject_name"
    fi
done
