#!/usr/bin/env bash
# Synb0-DisCo input preparation and execution for Age-ility.
# Configure the checkout and cohort paths before running individual stages.

docker --version

git clone https://github.com/MASILab/Synb0-DISCO.git
cd Synb0-DISCO

# Workflow implementation: Sedigheh Dargahi.


# The source AP/PA labels are reversed relative to the effective distortion direction.


SRC_DIR="/path/to/your/project_root/external_data/age-ility/data_preprocessing_AP/b0_ageility_NIMHspace"
DST_BASE="/path/to/your/project_root/external_data/age-ility/synb0/INPUTS"

mkdir -p "$DST_BASE"

shopt -s nullglob
files=("${SRC_DIR}"/*_b1000_AP_NIMHspace.nii.gz)

if [ ${#files[@]} -eq 0 ]; then
    echo "ERROR: No files found matching ${SRC_DIR}/*_b1000_AP_NIMHspace.nii.gz"
    exit 1
fi

for src_file in "${files[@]}"; do
    filename=$(basename "$src_file")
    session=$(echo "$filename" | sed 's/_b1000_AP_NIMHspace\.nii\.gz//')

    if [ -z "$session" ]; then
        echo "Could not parse session from '$filename', skipping."
        continue
    fi

    dst_dir="${DST_BASE}/${session}"

    mkdir -p "$dst_dir"

    echo "Copying ses_${session}: $src_file to $dst_dir/"
    cp "$src_file" "$dst_dir/b0.nii.gz"

    if [ $? -eq 0 ]; then
        echo "   Done"
    else
        echo " FAILED for ses_${session}"
    fi
done

echo "Stage completed."


# 2) Copy the T1 images


input_dir=/path/to/your/project_root/external_data/age-ility/age-ility_data
output_base_dir=/path/to/your/project_root/external_data/age-ility/synb0/INPUTS  

echo "Searching for T1 images in: $input_dir"

shopt -s nullglob

for anat_dir in "$input_dir"/*/T1; do
    [ -d "$anat_dir" ] || continue

    subject_folder=$(basename "$(dirname "$anat_dir")")
    echo "-----------------------------------------"
    echo "Found anat directory for subject: $subject_folder"

    t1_candidates=( "$anat_dir"/*_T1_DEFACED.nii )
    echo "  DEBUG: glob expanded to: ${t1_candidates[*]:-(none)}"

    if [ ${#t1_candidates[@]} -eq 0 ]; then
        echo "  No T1 image found for subject $subject_folder in $anat_dir"
        continue
    fi

    t1_file="${t1_candidates[0]}"
    echo "  T1 file found: $t1_file"

    output_dir="$output_base_dir/$subject_folder"
    cp "$t1_file" "$output_dir/T1.nii.gz"
    echo "  Copied to: $output_dir/T1.nii.gz"
done
echo "Stage completed."

       

# Configure FREESURFER_LICENSE with the local FreeSurfer license path.
# `--notopup` defers TOPUP to the study wrapper; omit `--stripped` so the
# container performs T1 skull stripping.


INPUTS=/path/to/your/project_root/external_data/age-ility/synb0/INPUTS
OUTPUTS=/path/to/your/project_root/external_data/age-ility/synb0/OUTPUTS
FREESURFER_LICENSE=/path/to/your/freesurfer/license.txt

for subject_directory in "$INPUTS"/*; do
    [ -d "$subject_directory" ] || continue
    subject_name=$(basename "$subject_directory")

    echo "Session: $subject_name"

    for f in T1.nii.gz b0.nii.gz; do
        if [ ! -f "$subject_directory/$f" ]; then
            echo " missing $f in $subject_directory, skipping."
            continue 2
        fi
    done

    mkdir -p "$OUTPUTS/$subject_name"

    sudo docker run --rm \
    -v "${subject_directory}":/INPUTS \
    -v "${OUTPUTS}/${subject_name}":/OUTPUTS \
    -v "$FREESURFER_LICENSE":/extra/freesurfer/license.txt \
    --user "$(id -u)":"$(id -g)" \
    leonyichencai/synb0-disco:v3.1 \
        --t1 /INPUTS/T1.nii.gz \
        --b0 /INPUTS/b0.nii.gz \
        --notopup

    echo "Done: $subject_name"
done

echo "Stage completed."

# 4) Merge the smoothed distorted b0 (b0_d_smooth) and the synthetic undistorted b0 (b0_u)


OUTPUTS=/path/to/your/project_root/external_data/age-ility/synb0/OUTPUTS

for subject_directory in "$OUTPUTS"/*; do

    echo "Processing subject: $subject_directory"

    subject_name=$(basename "$subject_directory")
    echo "Subject: $subject_name"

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


# 5) Run TOPUP on the merged distorted and synthetic b0, using the NIMH acquisition-parameter file


b0_all_file=/path/to/your/project_root/external_data/age-ility/synb0/OUTPUTS
acq_params_file="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)/configs/topup/acq_params_synb0.txt"
topup_output_dir=/path/to/your/project_root/external_data/age-ility/synb0/Synb0_TOPUP_FM
config_file="b02b0.cnf"

for subject_directory in "$b0_all_file"/*; do

    [ -d "$subject_directory" ] || continue

    echo "Processing subject directory: $subject_directory"

    subject_name=$(basename "$subject_directory")
    echo " ses number: $subject_name"

    b0_all_path="$subject_directory/b0_all.nii.gz"

    subject_topup_dir="$topup_output_dir/$subject_name"
    mkdir -p "$subject_topup_dir"

    if [ -f "$b0_all_path" ]; then

        start_time=$(date +%s)
        echo "TOPUP started at: $(date '+%Y-%m-%d %H:%M:%S')"

        topup --imain="$b0_all_path" \
              --datain="$acq_params_file" \
              --config="$config_file" \
              --out="$subject_topup_dir/synb0_topup_FM_coef" \
              --fout="$subject_topup_dir/synb0_topup_FM_Hz" \
              --iout="$subject_topup_dir/synb0_topup_b0_corrected" \
              --verbose
        
        end_time=$(date +%s)
        elapsed=$(( end_time - start_time ))
        elapsed_min=$(( elapsed / 60 ))
        elapsed_sec=$(( elapsed % 60 ))

        echo "TOPUP applied successfully to $b0_all_path"
        echo "TOPUP finished at: $(date '+%Y-%m-%d %H:%M:%S')"
        echo "Time taken for $subject_name: ${elapsed_min}m ${elapsed_sec}s (${elapsed}s total)"
    else
        echo "b0_all.nii.gz not found for $subject_name. Skipping..."
    fi

    echo "---------------------------------------"

done

echo "Stage completed."


