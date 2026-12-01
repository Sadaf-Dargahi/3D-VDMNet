#!/usr/bin/env bash
# Synb0-DisCo input preparation and execution for MASSIVE.
# Configure the checkout and cohort paths before running individual stages.

docker --version

git clone https://github.com/MASILab/Synb0-DISCO.git
cd Synb0-DISCO

# Workflow implementation: Sedigheh Dargahi.


# The source AP/PA labels are reversed relative to the effective distortion
# direction. Use the P+ volume from each of the 18 sessions on the NIMH grid.


SRC_DIR="/path/to/your/project_root/external_data/MASSIVE/data_preprocessing_AP/b0_MASSIVE_NIMHspace"
DST_BASE="/path/to/your/project_root/external_data/MASSIVE/synb0/INPUTS"

mkdir -p "$DST_BASE"

shopt -s nullglob
files=("${SRC_DIR}"/ses_*_pos_AP_NIMHspace.nii.gz)

if [ ${#files[@]} -eq 0 ]; then
    echo "ERROR: No files found matching ${SRC_DIR}/ses_*_pos_AP_NIMHspace.nii.gz"
    exit 1
fi

for src_file in "${files[@]}"; do
    filename=$(basename "$src_file")
    session=$(echo "$filename" | sed 's/ses_\(.*\)_pos_AP_NIMHspace\.nii\.gz/\1/')

    if [ -z "$session" ]; then
        echo "Could not parse session from '$filename', skipping."
        continue
    fi

    dst_dir="${DST_BASE}/ses_${session}"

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


# 2) Use the T1 image of the first session (T1-ses-1-1) for every session


input_dir=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data/Anatomical_data/T1
output_base_dir=/path/to/your/project_root/external_data/MASSIVE/synb0/INPUTS  

t1_file="$input_dir/T1-session1-1.nii"

if [ ! -f "$t1_file" ]; then
    echo "T1 file not found at $t1_file. Exiting."
    exit 1
fi

echo "T1 file found: $t1_file"

for ses_dir in "$output_base_dir"/ses_*; do  
    [ -d "$ses_dir" ] || continue
    session=$(basename "$ses_dir")
    echo "Processing $session"
    gzip -c "$t1_file" > "$ses_dir/T1.nii.gz"  
    echo "  Copied and compressed to: $ses_dir/T1.nii.gz"
done

echo "Stage completed."

       

# Configure FREESURFER_LICENSE with the local FreeSurfer license path.
# `--notopup` defers TOPUP to the study wrapper; omit `--stripped` so the
# container performs T1 skull stripping.


INPUTS=/path/to/your/project_root/external_data/MASSIVE/synb0/INPUTS
OUTPUTS=/path/to/your/project_root/external_data/MASSIVE/synb0/OUTPUTS
FREESURFER_LICENSE=/path/to/your/freesurfer/license.txt

for subject_directory in "$INPUTS"/ses_*; do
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


OUTPUTS=/path/to/your/project_root/external_data/MASSIVE/synb0/OUTPUTS

for subject_directory in "$OUTPUTS"/ses_*; do

    echo "Processing session: $subject_directory"

    subject_name=$(basename "$subject_directory")
    echo "Ses number: $subject_name"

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


# Run TOPUP on the merged distorted and synthetic b0, using the NIMH acquisition-parameter file


b0_all_file=/path/to/your/project_root/external_data/MASSIVE/synb0/OUTPUTS
acq_params_file="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)/configs/topup/acq_params_synb0.txt"
topup_output_dir=/path/to/your/project_root/external_data/MASSIVE/synb0/Synb0_TOPUP_FM
config_file="b02b0.cnf"

for subject_directory in "$b0_all_file"/ses_*; do

    [ -d "$subject_directory" ] || continue

    echo "Processing subject directory: $subject_directory"

    subject_name=$(basename "$subject_directory")
    echo " ses number: $subject_name"

    b0_all_path="$subject_directory/b0_all.nii.gz"

    subject_topup_dir="$topup_output_dir/$subject_name"
    mkdir -p "$subject_topup_dir"

    if [ -f "$b0_all_path" ]; then
        topup --imain="$b0_all_path" \
              --datain="$acq_params_file" \
              --config="$config_file" \
              --out="$subject_topup_dir/synb0_topup_FM_coef" \
              --fout="$subject_topup_dir/synb0_topup_FM_Hz" \
              --iout="$subject_topup_dir/synb0_topup_b0_corrected" \
              --verbose

        echo "TOPUP applied successfully to $b0_all_path"
    else
        echo "b0_all.nii.gz not found for $subject_name. Skipping..."
    fi

    echo "---------------------------------------"

done

echo "Stage completed."


