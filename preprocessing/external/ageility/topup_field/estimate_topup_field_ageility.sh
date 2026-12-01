#!/usr/bin/env bash


# Use the previously extracted b1000_A_P and b1000_P_A volumes. Source AP/PA
# labels are reversed relative to the effective distortion direction.


# 1') Resample the PA b0 to the NIMH grid with FLIRT


b0_NIMH_reference=/path/to/your/raw_data/NIMH/sub-REFERENCE_SUBJECT_ID/ses-01/dwi/sub-REFERENCE_SUBJECT_ID_ses-01_dir-flipped_dwi.nii.gz
b0_ageility_input=/path/to/your/project_root/external_data/age-ility/age-ility_data
b0_out=/path/to/your/project_root/external_data/age-ility/TOPUP/TOPUP_FM

for b0_ageility in "$b0_ageility_input"/*/b1000_P_A/*_b1000_P_A_DEFACED.nii.gz; do

    if [ -e "$b0_ageility" ]; then
        ses_name=$(basename "$(dirname "$(dirname "$b0_ageility")")")

        out_dir="$b0_out/b1000_P_A_NIMHspace/$ses_name"
        mkdir -p "$out_dir"

        file_name=$(basename "$b0_ageility" .nii.gz)

        flirt -in "$b0_ageility" \
              -ref "$b0_NIMH_reference" \
              -out "$out_dir/${file_name}_NIMHspace.nii.gz" \
              -applyxfm
    else
        echo "b0_ageility file not found: $b0_ageility"
    fi

done

# 1') Resample the AP b0 to the NIMH grid with FLIRT


b0_NIMH_reference=/path/to/your/raw_data/NIMH/sub-REFERENCE_SUBJECT_ID/ses-01/dwi/sub-REFERENCE_SUBJECT_ID_ses-01_dir-unflipped_dwi.nii.gz
b0_ageility_input=/path/to/your/project_root/external_data/age-ility/age-ility_data
b0_out=/path/to/your/project_root/external_data/age-ility/TOPUP/TOPUP_FM

for b0_ageility in "$b0_ageility_input"/*/b1000_A_P/*_b1000_A_P_DEFACED.nii.gz; do

    if [ -e "$b0_ageility" ]; then
        ses_name=$(basename "$(dirname "$(dirname "$b0_ageility")")")

        out_dir="$b0_out/b1000_A_P_NIMHspace/$ses_name"
        mkdir -p "$out_dir"

        file_name=$(basename "$b0_ageility" .nii.gz)

        flirt -in "$b0_ageility" \
              -ref "$b0_NIMH_reference" \
              -out "$out_dir/${file_name}_NIMHspace.nii.gz" \
              -applyxfm
    else
        echo "b0_ageility file not found: $b0_ageility"
    fi

done

# 2) Merge the effective AP and PA volumes. Source labels are reversed relative
# to the distortion direction. Preserve AP first and PA second for the TOPUP
# movement-parameter convention: b1000_P_A_NIMHspace, then b1000_A_P_NIMHspace.

parent_directory=/path/to/your/project_root/external_data/age-ility/TOPUP/TOPUP_FM

for ap_file in "$parent_directory"/b1000_P_A_NIMHspace/*/*_b1000_P_A_DEFACED_NIMHspace.nii.gz; do

    ses_name=$(basename "$ap_file" | sed -E 's/([A-Z0-9]+)_b1000_P_A_DEFACED_NIMHspace\.nii\.gz/\1/')

    pa_file="$parent_directory/b1000_A_P_NIMHspace/${ses_name}/${ses_name}_b1000_A_P_DEFACED_NIMHspace.nii.gz"

    if [ -e "$pa_file" ]; then
        echo "Subject: $ses_name"

        out_dir="$parent_directory/fslmerge/${ses_name}_b1000_AP_PA_DEFACED_NIMHspace"
        mkdir -p "$out_dir"

        fslmerge -t "$out_dir/${ses_name}_b1000_AP_PA_DEFACED_NIMHspace.nii.gz" "$ap_file" "$pa_file"
    else
        echo "AP or PA file not found for $ses_name"
    fi

done

echo "End processing subjects"


# 3) Run TOPUP


parent_directory=/path/to/your/project_root/external_data/age-ility/TOPUP/TOPUP_FM
acq_param_file="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)/configs/topup/acq_params_reverse_pe.txt"
config_file="b02b0.cnf"

for input_file in "$parent_directory"/fslmerge/*_b1000_AP_PA_DEFACED_NIMHspace/*_b1000_AP_PA_DEFACED_NIMHspace.nii.gz; do

    if [ -e "$input_file" ]; then

        ses_name=$(basename "$(dirname "$input_file")" | sed 's/_b1000_AP_PA_DEFACED_NIMHspace//')

        output_directory="$parent_directory/TOPUP_RESULTS/$ses_name"
        mkdir -p "$output_directory"

        echo "Processing: $input_file"
        echo "-------------------------------------------"

        start_time=$(date +%s)

        topup \
          --imain="$input_file" \
          --datain="$acq_param_file" \
          --config="$config_file" \
          --out="$output_directory/topup_FM_coef" \
          --fout="$output_directory/topup_FM_Hz" \
          --iout="$output_directory/topup_b0_corrected" \
          --verbose

        end_time=$(date +%s)
        runtime=$((end_time - start_time))

        echo "Topup completed for $ses_name."
        echo "Time taken: ${runtime} seconds"
        echo "-------------------------------------------"

    else
        echo "Input file not found: $input_file"
    fi

done

echo "Stage completed."
