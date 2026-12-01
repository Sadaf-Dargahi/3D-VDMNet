#!/usr/bin/env bash


# TOPUP reference fields for MASSIVE
# The source metadata contains 816 b0 volumes from 18 sessions with A+, P+,
# A-, and P- encodings. Pair volumes with the same polarity.


# Source metadata: session 1 uses A+ volume 0 and P+ volume 1.


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/fslroi/AP

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_1_pos_AP.nii.gz" 0 1


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/fslroi/PA

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_1_pos_PA.nii.gz" 1 1


# Source metadata: session 4 uses A+ volume 4 and P+ volume 6.


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_4/fslroi/AP

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_4_pos_AP.nii.gz" 4 1


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_4/fslroi/PA

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_4_pos_PA.nii.gz" 5 1


# Source metadata: session 6 uses A+ volume 8 and P+ volume 9.


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_6/fslroi/AP

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_6_pos_AP.nii.gz" 8 1


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_6/fslroi/PA

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_6_pos_PA.nii.gz" 9 1


# Source metadata: session 2 uses A+ volume 24 and P+ volume 25.


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_2/fslroi/AP

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_2_pos_AP.nii.gz" 24 1


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_2/fslroi/PA

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_2_pos_PA.nii.gz" 25 1


# Source metadata: session 8 uses A+ volume 28 and P+ volume 29.


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_8/fslroi/AP

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_8_pos_AP.nii.gz" 28 1


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_8/fslroi/PA

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_8_pos_PA.nii.gz" 29 1


# Source metadata: session 5 uses A+ volume 36 and P+ volume 37.


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_5/fslroi/AP

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_5_pos_AP.nii.gz" 36 1


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_5/fslroi/PA

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_5_pos_PA.nii.gz" 37 1


# Source metadata: session 7 uses A+ volume 44 and P+ volume 45.


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_7/fslroi/AP

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_7_pos_AP.nii.gz" 44 1


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_7/fslroi/PA

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_7_pos_PA.nii.gz" 45 1


# Source metadata: session 3 uses A+ volume 72 and P+ volume 73.


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_3/fslroi/AP

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_3_pos_AP.nii.gz" 72 1


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_3/fslroi/PA

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_3_pos_PA.nii.gz" 73 1


# Source metadata: readout time (RE) 0.024 for sessions 1-8 and 0.025 for sessions 9-18; TOPUP below uses the shared NIMH acquisition-parameter file.

# Source metadata: session 16 uses A+ volume 340 and P+ volume 341.


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_16/fslroi/AP

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_16_pos_AP.nii.gz" 340 1


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_16/fslroi/PA

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_16_pos_PA.nii.gz" 341 1


# Source metadata: session 12 uses A+ volume 344 and P+ volume 345.


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_12/fslroi/AP

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_12_pos_AP.nii.gz" 344 1


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_12/fslroi/PA

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_12_pos_PA.nii.gz" 345 1


# Source metadata: session 17 uses A+ volume 348 and P+ volume 349.


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_17/fslroi/AP

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_17_pos_AP.nii.gz" 348 1


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_17/fslroi/PA

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_17_pos_PA.nii.gz" 349 1


# Source metadata: session 13 uses A+ volume 352 and P+ volume 353.


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_13/fslroi/AP

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_13_pos_AP.nii.gz" 352 1


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_13/fslroi/PA

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_13_pos_PA.nii.gz" 353 1


# Source metadata: session 15 uses A+ volume 360 and P+ volume 361.


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_15/fslroi/AP

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_15_pos_AP.nii.gz" 360 1


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_15/fslroi/PA

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_15_pos_PA.nii.gz" 361 1


# Source metadata: session 14 uses A+ volume 372 and P+ volume 373.


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_14/fslroi/AP

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_14_pos_AP.nii.gz" 372 1


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_14/fslroi/PA

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_14_pos_PA.nii.gz" 373 1


# Source metadata: session 18 uses A+ volume 388 and P+ volume 389.


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_18/fslroi/AP

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_18_pos_AP.nii.gz" 388 1


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_18/fslroi/PA

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_18_pos_PA.nii.gz" 389 1


# Source metadata: session 11 uses A+ volume 392 and P+ volume 393.


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_11/fslroi/AP

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_11_pos_AP.nii.gz" 392 1


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_11/fslroi/PA

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_11_pos_PA.nii.gz" 393 1


# Source metadata: session 10 uses A+ volume 420 and P+ volume 421.


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_10/fslroi/AP

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_10_pos_AP.nii.gz" 420 1


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_10/fslroi/PA

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_10_pos_PA.nii.gz" 421 1


# Source metadata: session 9 uses A+ volume 456 and P+ volume 457.


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_9/fslroi/AP

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_9_pos_AP.nii.gz" 456 1


parent_directory=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data
output_directory=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM/ses_9/fslroi/PA

mkdir -p "$output_directory"

dwi_file="$parent_directory/b0.nii"
fslroi "$dwi_file" "$output_directory/ses_9_pos_PA.nii.gz" 457 1


# Resample the PA b0 to the NIMH grid with FLIRT for all sessions


b0_NIMH_reference=/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/b0_masked/AP_sub-REFERENCE_SUBJECT_ID_b0_masked.nii.gz
b0_MASSIVE_input=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM

for b0_MASSIVE in "$b0_MASSIVE_input"/ses_*/fslroi/PA/ses_*_pos_PA.nii.gz; do

    if [ -e "$b0_MASSIVE" ]; then
        ses_name=$(basename "$(dirname "$(dirname "$(dirname "$b0_MASSIVE")")")")
        out_dir="$b0_MASSIVE_input/$ses_name/fslroi/PA_NIMHspace"
        mkdir -p "$out_dir"

        file_name=$(basename "$b0_MASSIVE" .nii.gz)

        flirt -in "$b0_MASSIVE" \
              -ref "$b0_NIMH_reference" \
              -out "$out_dir/${file_name}_NIMHspace.nii.gz" \
              -applyxfm
    else
        echo "b0_MASSIVE file not found: $b0_MASSIVE"
    fi

done

# Resample the AP b0 to the NIMH grid with FLIRT for all sessions


b0_NIMH_reference=/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/b0_masked/AP_sub-REFERENCE_SUBJECT_ID_b0_masked.nii.gz
b0_MASSIVE_input=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM

for b0_MASSIVE in "$b0_MASSIVE_input"/ses_*/fslroi/AP/ses_*_pos_AP.nii.gz; do

    if [ -e "$b0_MASSIVE" ]; then
        ses_name=$(basename "$(dirname "$(dirname "$(dirname "$b0_MASSIVE")")")")
        out_dir="$b0_MASSIVE_input/$ses_name/fslroi/AP_NIMHspace"
        mkdir -p "$out_dir"

        file_name=$(basename "$b0_MASSIVE" .nii.gz)

        flirt -in "$b0_MASSIVE" \
              -ref "$b0_NIMH_reference" \
              -out "$out_dir/${file_name}_NIMHspace.nii.gz" \
              -applyxfm
    else
        echo "b0_MASSIVE file not found: $b0_MASSIVE"
    fi

done


# The AP and PA b0 images are visibly misaligned, so they are rigidly registered before being merged as TOPUP input


set -euo pipefail

base_dir="/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM"

for session_dir in "$base_dir"/ses_*; do

    [ -d "$session_dir" ] || continue

    session=$(basename "$session_dir")

    echo "==================================="
    echo "Processing $session"
    echo "==================================="

    AP="$session_dir/fslroi/AP_NIMHspace/${session}_pos_AP_NIMHspace.nii.gz"

    PA="$session_dir/fslroi/PA_NIMHspace/${session}_pos_PA_NIMHspace.nii.gz"

    output_dir="$session_dir/fslroi/AP_NIMHspace_flirttoPA"

    mkdir -p "$output_dir"

    if [ ! -f "$AP" ] || [ ! -f "$PA" ]; then
        echo "WARNING: Missing AP or PA for $session"
        continue
    fi

    registered_AP="$output_dir/${session}_pos_AP_flirttoPA.nii.gz"
    matrix="$output_dir/${session}_AP_to_PA_rigid.mat"

    flirt \
        -in "$AP" \
        -ref "$PA" \
        -out "$registered_AP" \
        -omat "$matrix" \
        -dof 6

    echo "Completed $session"
    echo "Registered AP: $registered_AP"
    echo "Matrix: $matrix"

done

echo "All sessions processed."


# Merge effective AP and PA volumes for all sessions. Source labels are reversed
# relative to the distortion direction. Preserve AP first and PA second for the
# TOPUP movement-parameter convention: PA_NIMHspace, then AP_NIMHspace.

parent_directory='/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM'

for ap_file in "$parent_directory"/ses_*/fslroi/PA_NIMHspace/ses_*_pos_PA_NIMHspace.nii.gz; do

    ses_name=$(basename "$ap_file" | sed -E 's/ses_([A-Z0-9]+)_pos_PA_NIMHspace\.nii\.gz/\1/')

    pa_file="$parent_directory/ses_${ses_name}/fslroi/AP_NIMHspace_flirttoPA/ses_${ses_name}_pos_AP_flirttoPA.nii.gz"

    if [ -e "$pa_file" ]; then
        echo "Subject: $ses_name"

        out_dir="$parent_directory/ses_${ses_name}/fslmerge_new/AP_PA_NIMHspace"
        mkdir -p "$out_dir"

        fslmerge -t "$out_dir/ses_${ses_name}_AP_PA_NIMHspace.nii.gz" "$ap_file" "$pa_file"
    else
        echo "AP or PA file not found for $ses_name"
    fi

done

echo "End processing subjects"


# Run TOPUP for all sessions


parent_directory='/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM'
acq_param_file="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)/configs/topup/acq_params_reverse_pe.txt"
config_file="b02b0.cnf"

for input_file in "$parent_directory"/ses_*/fslmerge_new/AP_PA_NIMHspace/ses_*_AP_PA_NIMHspace.nii.gz; do

    if [ -e "$input_file" ]; then

        ses_name=$(basename "$(dirname "$(dirname "$(dirname "$input_file")")")")

        output_directory="$parent_directory/$ses_name/TOPUP_RESULTS_new"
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

echo "---End processing all sessions---"
