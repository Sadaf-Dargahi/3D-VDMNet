#!/usr/bin/env bash

# MASSIVE preprocessing: extract b0, resample to the NIMH b0 grid, rigidly
# register T1 to b0, and apply the dilated T1 mask.
# TOPUP reference fields are prepared separately. Source AP/PA labels are
# reversed relative to the effective distortion direction; the TOPUP workflow
# applies the corresponding ordering. P+ is extracted from all 18 sessions and
# resampled to the NIMH grid.


 # 1'') Copy the b0 images from the TOPUP preparation folder


b0_MASSIVE_TU=/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM
b0_MASSIVE_output=/path/to/your/project_root/external_data/MASSIVE/data_preprocessing_AP/b0_MASSIVE_NIMHspace

mkdir -p "$b0_MASSIVE_output"

for b0_MASSIVE in "$b0_MASSIVE_TU"/ses_*/fslroi/PA_NIMHspace/ses_*_PA_NIMHspace.nii.gz; do
    if [ -e "$b0_MASSIVE" ]; then
        base=$(basename "$b0_MASSIVE")
        new_name="${base/_PA_NIMHspace.nii.gz/_AP_NIMHspace.nii.gz}"
        cp "$b0_MASSIVE" "$b0_MASSIVE_output/$new_name"
        echo "Copied: $base -> $new_name"
    else
        echo "File not found: $b0_MASSIVE"
    fi
done


# 2) Create a T1 brain mask with FastSurfer (seg_only)


input_dir=/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data/Anatomical_data/T1
output_base_dir=/path/to/your/project_root/external_data/MASSIVE/data_preprocessing_AP/T1org_mask

freesurfer_license="/path/to/your/freesurfer/license.txt"
fastsurfer_container="/path/to/your/fastsurfer-gpu.sif"

echo "Start"

if [ ! -d "$input_dir" ]; then
  echo "Error: Input directory not found at $input_dir. Exiting."
  exit 1
fi

if [ ! -f "$freesurfer_license" ]; then
  echo "Error: FreeSurfer license file not found at $freesurfer_license. Exiting."
  exit 1
fi

t1_file="$input_dir/T1-session1-1.nii"

if [ ! -f "$t1_file" ]; then
    echo "Error: T1 file not found at $t1_file. Exiting."
    exit 1
fi

echo "T1 file found: $t1_file"

t1_file=$(readlink -f "$t1_file")
t1_dir=$(dirname "$t1_file")

output_dir="$output_base_dir"
mkdir -p "$output_dir"

start_time=$(date +%s.%N)

apptainer exec --nv --userns \
    --bind "$t1_dir":/input_t1 \
    --bind "$output_dir":/output \
    --bind "$freesurfer_license":/license.txt \
    "$fastsurfer_container" \
    bash /fastsurfer/run_fastsurfer.sh \
    --sid "T1_brain_mask" \
    --sd /output \
    --t1 "/input_t1/$(basename "$t1_file")" \
    --fs_license /license.txt \
    --parallel --3T \
    --seg_only

end_time=$(date +%s.%N)
processing_time=$(echo "$end_time - $start_time" | bc)

echo "Processing time: $processing_time seconds"
echo "Stage completed."

# Convert the FastSurfer brain mask from MGZ to NIfTI (native T1 space)

export FREESURFER_HOME=/usr/local/freesurfer
source $FREESURFER_HOME/SetUpFreeSurfer.sh
output_base_dir=/path/to/your/project_root/external_data/MASSIVE/data_preprocessing_AP/T1org_mask

echo "---Start conversion of mgz to nii.gz---"

for mgz_file in "$output_base_dir"/*/mri/mask.mgz; do
    subject=$(basename "$(dirname "$(dirname "$mgz_file")")")
    nii_file="${mgz_file%.mgz}.nii.gz"
    mri_convert "$mgz_file" "$nii_file"
    echo "Converted $mgz_file to $nii_file"
done

echo "---End conversion of mgz to nii.gz---"


# Convert the FastSurfer T1 (orig_nu) from MGZ to NIfTI (native T1 space)

export FREESURFER_HOME=/usr/local/freesurfer
source $FREESURFER_HOME/SetUpFreeSurfer.sh
output_base_dir=/path/to/your/project_root/external_data/MASSIVE/data_preprocessing_AP/T1org_mask

echo "---Start conversion of mgz to nii.gz---"

for mgz_file in "$output_base_dir"/*/mri/orig_nu.mgz; do
    subject=$(basename "$(dirname "$(dirname "$mgz_file")")")
    nii_file="${mgz_file%.mgz}.nii.gz"
    mri_convert "$mgz_file" "$nii_file"
    echo "Converted $mgz_file to $nii_file"
done

echo "---End conversion of mgz to nii.gz---"


# 3) Dilate the T1 brain mask in native T1 space (10 fslmaths -dilM passes).


T1org_mask="/path/to/your/project_root/external_data/MASSIVE/data_preprocessing_AP/T1org_mask"
T1org_dilated_mask="/path/to/your/project_root/external_data/MASSIVE/data_preprocessing_AP/T1org_dilated_mask"

mkdir -p "$T1org_dilated_mask"
echo "Start dilating"

mask_file="$T1org_mask/T1_brain_mask/mri/mask.nii.gz"

if [ ! -f "$mask_file" ]; then
    echo "Error: No mask.nii.gz found at $mask_file. Exiting."
    exit 1
fi

dilated_mask_file="$T1org_dilated_mask/T1_brain_mask_mask_dil10.nii.gz"

echo "  mask : $mask_file"
echo "  out  : $dilated_mask_file"

fslmaths "$mask_file" -dilM -dilM -dilM -dilM -dilM -dilM -dilM -dilM -dilM -dilM -bin "$dilated_mask_file"

echo "Stage completed."

# 3') Copy the dilated T1 brain mask to every session


SOURCE_MASK="/path/to/your/project_root/external_data/MASSIVE/data_preprocessing_AP/T1org_dilated_mask/T1_brain_mask_mask_dil10.nii.gz"
MASK_DIR="/path/to/your/project_root/external_data/MASSIVE/data_preprocessing_AP/T1org_dilated_mask"
B0_DIR="/path/to/your/project_root/external_data/MASSIVE/data_preprocessing_AP/b0_MASSIVE_NIMHspace"

if [ ! -f "$SOURCE_MASK" ]; then
    echo "ERROR: Source mask not found: $SOURCE_MASK"
    exit 1
fi

for b0_file in "$B0_DIR"/ses_*_pos_AP_NIMHspace.nii.gz; do
    fname=$(basename "$b0_file")

    ses_id="${fname%_pos_AP_NIMHspace.nii.gz}"

    target_dir="${MASK_DIR}/${ses_id}_T1_brain_mask_mask"
    target_file="${target_dir}/${ses_id}_T1_brain_mask_mask_dil10.nii.gz"

    mkdir -p "$target_dir"

    cp "$SOURCE_MASK" "$target_file"

    echo "Created: $target_file"
done

echo "Done! All session folders created under: $MASK_DIR"


# A separate T1-to-b0 rigid registration is estimated for every MASSIVE session.
# A transform estimated from one session is not reused for the other sessions.

set -euo pipefail

b0_dir="/path/to/your/project_root/external_data/MASSIVE/data_preprocessing_AP/b0_MASSIVE_NIMHspace"

T1_file="/path/to/your/project_root/external_data/MASSIVE/data_preprocessing_AP/T1org_mask/T1_brain_mask/mri/orig_nu.nii.gz"

output_dir="/path/to/your/project_root/external_data/MASSIVE/data_preprocessing_AP/rigid_T1fastsurfer_b0NS"

mkdir -p "$output_dir"

T1_std="$output_dir/orig_nu_reoriented.nii.gz"
fslreorient2std "$T1_file" "$T1_std"

for b0_file in "$b0_dir"/ses_*_pos_AP_NIMHspace.nii.gz; do

    fname=$(basename "$b0_file")
    ses_id="${fname/_pos_AP_NIMHspace.nii.gz/}"

    echo
    echo "======================================"
    echo "Registering $ses_id"
    echo "======================================"

    out_img="$output_dir/${ses_id}_rigid_T1fastsurfer_b0NS.nii.gz"
    out_mat="$output_dir/${ses_id}_rigid_T1fastsurfer_b0NS.mat"

    flirt \
        -in "$T1_std" \
        -ref "$b0_file" \
        -out "$out_img" \
        -omat "$out_mat" \
        -dof 6 \
        -cost normmi \
        -searchrx -30 30 -searchry -30 30 -searchrz -30 30

    echo "T1:     $T1_file"
    echo "b0:     $b0_file"
    echo "output: $out_img"
    echo "matrix: $out_mat"

done

echo "Done."


# 5) Transform the dilated T1 mask to b0 space with the FLIRT matrix (output: d_t1mask_b0space_t1fs)

mat_fastsurfer_folder="/path/to/your/project_root/external_data/MASSIVE/data_preprocessing_AP/rigid_T1fastsurfer_b0NS"
T1org_dilated_mask="/path/to/your/project_root/external_data/MASSIVE/data_preprocessing_AP/T1org_dilated_mask"
b0_MASSIVE_NIMHspace="/path/to/your/project_root/external_data/MASSIVE/data_preprocessing_AP/b0_MASSIVE_NIMHspace" 
d_t1mask_b0space_t1fs="/path/to/your/project_root/external_data/MASSIVE/data_preprocessing_AP/d_t1mask_b0space_t1fs"

mkdir -p "$d_t1mask_b0space_t1fs"

for subj_dir in "$T1org_dilated_mask"/ses_*_T1_brain_mask_mask; do
    [ -d "$subj_dir" ] || continue

    subj_folder=$(basename "$subj_dir")          
    subj=${subj_folder%%_T1_brain_mask_mask}    

    echo "Subject: $subj"

    mask_file="$subj_dir/${subj_folder}_dil10.nii.gz"
    if [ ! -f "$mask_file" ]; then
        echo " Dilated mask not found: $mask_file  : skip"
        continue
    fi
    echo "  Dilated T1 mask: $mask_file"

    b0_file="$b0_MASSIVE_NIMHspace/${subj}_pos_AP_NIMHspace.nii.gz" 
    if [ ! -f "$b0_file" ]; then
        echo " b0 file not found: $b0_file  : skip"
        continue
    fi
    echo "  b0 reference:    $b0_file"

    mat_file="$mat_fastsurfer_folder/${subj}_rigid_T1fastsurfer_b0NS.mat"
    if [ ! -f "$mat_file" ]; then
        echo "  Matrix not found: $mat_file  : skip"
        continue
    fi
    echo "  mat file:       $mat_file"

    out_mask="$d_t1mask_b0space_t1fs/AP_${subj}_d_t1mask_b0space_t1fs.nii.gz"
    echo "  Output mask:     $out_mask"

    mask_std="$d_t1mask_b0space_t1fs/${subj}_dil10_reoriented.nii.gz"
    fslreorient2std "$mask_file" "$mask_std"

    flirt \
      -in "$mask_std" \
      -ref "$b0_file" \
      -init "$mat_file" \
      -applyxfm \
      -interp nearestneighbour \
      -out "$out_mask"

    echo " Finished $subj"
    
done

echo "Stage completed."


# 6) Apply the dilated T1 mask in b0 space to the FastSurfer T1 (orig_nu_reoriented.nifti) and the b0
# Apply the mask to the T1 in b0 space and to the b0 (outputs: T1_masked, b0_masked)


b0_MASSIVE_NIMHspace="/path/to/your/project_root/external_data/MASSIVE/data_preprocessing_AP/b0_MASSIVE_NIMHspace"
T1_in_b0_dir="/path/to/your/project_root/external_data/MASSIVE/data_preprocessing_AP/rigid_T1fastsurfer_b0NS" 
mask_dir="/path/to/your/project_root/external_data/MASSIVE/data_preprocessing_AP/d_t1mask_b0space_t1fs"

out_T1_masked="/path/to/your/project_root/external_data/MASSIVE/data_preprocessing_AP/T1_masked"
out_b0_masked="/path/to/your/project_root/external_data/MASSIVE/data_preprocessing_AP/b0_masked"

mkdir -p "$out_T1_masked" "$out_b0_masked"

echo "Start applying b0-space mask to T1-in-b0 and b0_MASSIVE_NIMHspace" 

for b0_file in "$b0_MASSIVE_NIMHspace"/ses_*_pos_AP_NIMHspace.nii.gz; do 
    b0_base=$(basename "$b0_file")
    subj=${b0_base%%_pos_AP_NIMHspace.nii.gz}   # ses-*

    echo "Processing $subj"

    T1_file="$T1_in_b0_dir/${subj}_rigid_T1fastsurfer_b0NS.nii.gz" 
    if [ ! -f "$T1_file" ]; then
        echo " Missing T1-in-b0: $T1_file : skip"
        continue
    fi

    mask_file="$mask_dir/AP_${subj}_d_t1mask_b0space_t1fs.nii.gz"
    if [ ! -f "$mask_file" ]; then
        echo " Missing mask: $mask_file : skip"
        continue
    fi

    outT1="$out_T1_masked/AP_${subj}_T1_masked.nii.gz"
    outB0="$out_b0_masked/AP_${subj}_b0_masked.nii.gz"

    fslmaths "$T1_file" -mas "$mask_file" "$outT1"
    fslmaths "$b0_file" -mas "$mask_file" "$outB0"

    echo " T1 masked: $outT1"
    echo " b0 masked: $outB0"
    echo
done

echo "Stage completed."


# 7) Non-dilated T1 mask in b0 space, used for MI and b0 MSE evaluation (the dilated mask from step 5 is used for the VDM)
# Transform the non-dilated T1 mask (step 2) to b0 space with the FLIRT matrix from step 4 (output: t1mask_b0space_t1fs)
# The MRI directory contains one mask; copy it to each session as in stage 3.


# 7') Copy the T1 brain mask to every session


SOURCE_MASK="/path/to/your/project_root/external_data/MASSIVE/data_preprocessing_AP/T1org_mask/T1_brain_mask/mri/mask.nii.gz"
MASK_DIR="/path/to/your/project_root/external_data/MASSIVE/data_preprocessing_AP/T1org_mask"
B0_DIR="/path/to/your/project_root/external_data/MASSIVE/data_preprocessing_AP/b0_MASSIVE_NIMHspace"

if [ ! -f "$SOURCE_MASK" ]; then
    echo "ERROR: Source mask not found: $SOURCE_MASK"
    exit 1
fi

for b0_file in "$B0_DIR"/ses_*_pos_AP_NIMHspace.nii.gz; do
    fname=$(basename "$b0_file")

    ses_id="${fname%_pos_AP_NIMHspace.nii.gz}"

    target_dir="${MASK_DIR}/${ses_id}_T1_brain_mask"
    target_file="${target_dir}/${ses_id}_mask.nii.gz"

    mkdir -p "$target_dir"

    cp "$SOURCE_MASK" "$target_file"

    echo "Created: $target_file"
done

echo "Done! All session folders created under: $MASK_DIR"


mat_fastsurfer_folder="/path/to/your/project_root/external_data/MASSIVE/data_preprocessing_AP/rigid_T1fastsurfer_b0NS" 
T1org_mask="/path/to/your/project_root/external_data/MASSIVE/data_preprocessing_AP/T1org_mask"
b0_MASSIVE_NIMHspace="/path/to/your/project_root/external_data/MASSIVE/data_preprocessing_AP/b0_MASSIVE_NIMHspace" 
t1mask_b0space_t1fs="/path/to/your/project_root/external_data/MASSIVE/data_preprocessing_AP/t1mask_b0space_t1fs"

mkdir -p "$t1mask_b0space_t1fs"

for subj_dir in "$T1org_mask"/*_T1_brain_mask; do
    [ -d "$subj_dir" ] || continue

    subj_folder=$(basename "$subj_dir")          
    subj=${subj_folder%%_T1_brain_mask}    

    echo "Subject: $subj"

    mask_file="$subj_dir/${subj}_mask.nii.gz"
    if [ ! -f "$mask_file" ]; then
        echo "  mask not found: $mask_file  : skip"
        continue
    fi
    echo "   T1 mask: $mask_file"

    b0_file="$b0_MASSIVE_NIMHspace/${subj}_pos_AP_NIMHspace.nii.gz" 
    if [ ! -f "$b0_file" ]; then
        echo " b0 file not found: $b0_file  : skip"
        continue
    fi
    echo "  b0 reference:    $b0_file"

    mat_file="$mat_fastsurfer_folder/${subj}_rigid_T1fastsurfer_b0NS.mat" 
    if [ ! -f "$mat_file" ]; then
        echo "  Matrix not found: $mat_file  : skip"
        continue
    fi
    echo "  mat file:       $mat_file"

    out_mask="$t1mask_b0space_t1fs/AP_${subj}_t1mask_b0space_t1fs.nii.gz"
    echo "  Output mask:     $out_mask"

    mask_std="$t1mask_b0space_t1fs/${subj}_mask_reoriented.nii.gz"
    fslreorient2std "$mask_file" "$mask_std"

    flirt \
      -in "$mask_std" \
      -ref "$b0_file" \
      -init "$mat_file" \
      -applyxfm \
      -interp nearestneighbour \
      -out "$out_mask"

    echo " Finished $subj"
    
done

echo "Stage completed."
