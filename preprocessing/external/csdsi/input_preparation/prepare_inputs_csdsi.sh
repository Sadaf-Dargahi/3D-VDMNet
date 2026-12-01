#!/usr/bin/env bash
# CS-DSI preprocessing: extract b0, resample it to the NIMH reference grid,
# rigidly register T1 to b0, and apply the dilated T1 mask.
# Source phase-encoding labels differ from the effective distortion direction.
# The DWI file (`acq-HASC92`) contains 92 volumes, with the first two used as
# b0 volumes. The fmap file (`dir-PA`) contains eight volumes, with the first
# seven identified as b0 volumes from the accompanying b-values/b-vectors.

# Distorted (AP) b0 and T1 preparation
# 1) Extract the b0 with fslroi


parent_directory=/path/to/your/raw_data/ds004737
output_directory=/path/to/your/project_root/external_data/CS-DSI/data_preprocessing_AP/extractingb0

mkdir -p "$output_directory"

subject_directories=("$parent_directory"/sub-*)

for subject_directory in "${subject_directories[@]}"; do
    subject_name=$(basename "$subject_directory")

    # Labelled PA in the source data; AP in the study convention
    dwi_file="$subject_directory/ses-1/fmap/${subject_name}_ses-1_dir-PA_epi.nii.gz"

    if [ -e "$dwi_file" ]; then
        fslroi "$dwi_file" "$output_directory/${subject_name}_AP_b0.nii.gz" 0 1
    else
        echo "DWI file not found: $dwi_file"
    fi
done

# 1') Resample the b0 to the NIMH grid with FLIRT


b0_NIMH_reference=/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/b0_masked/AP_sub-REFERENCE_SUBJECT_ID_b0_masked.nii.gz
b0_CSDSI_input=/path/to/your/project_root/external_data/CS-DSI/data_preprocessing_AP/extractingb0
b0_CSDSI_output=/path/to/your/project_root/external_data/CS-DSI/data_preprocessing_AP/b0_CSDSI_NIMHspace

mkdir -p "$b0_CSDSI_output"

for b0_CSDSI in "$b0_CSDSI_input"/sub-*_AP_b0.nii.gz; do
    subject_name=$(basename "$b0_CSDSI" _AP_b0.nii.gz)

    if [ -e "$b0_CSDSI" ]; then
        flirt -in "$b0_CSDSI" \
              -ref "$b0_NIMH_reference" \
              -out "$b0_CSDSI_output/${subject_name}_AP_b0_NIMHspace.nii.gz" \
              -applyxfm
    else
        echo "b0_CSDSI file not found: $b0_CSDSI"
    fi
done


# 2) Create a T1 brain mask with FastSurfer (seg_only)


input_dir=/path/to/your/raw_data/ds004737
output_base_dir=/path/to/your/project_root/external_data/CS-DSI/data_preprocessing_AP/T1org_mask
freesurfer_license="/path/to/your/freesurfer/license.txt"
fastsurfer_container="/path/to/your/fastsurfer-gpu.sif"


echo "--- Start processing"

if [ ! -d "$input_dir" ]; then
  echo "Error: Input directory not found at $input_dir. Exiting."
  exit 1
fi

# Check license file exists *before* the loop
if [ ! -f "$freesurfer_license" ]; then
  echo "Error: FreeSurfer license file not found at $freesurfer_license. Exiting."
  exit 1
fi


find "$input_dir" -type d -name "sub-*" -print0 | while IFS= read -r -d $'\0' subject_root; do
    subject=$(basename "$subject_root")
    echo "Processing subject: $subject"

    t1_file=$(find "$subject_root" -name "*_T1w.nii.gz")

    if [ -z "$t1_file" ]; then
        echo "No T1 image found for $subject. Skipping..."
        continue
    fi

    echo "T1 file found: $t1_file"
    
    t1_file=$(readlink -f "$t1_file")
    t1_dir=$(dirname "$t1_file")

    output_dir="$output_base_dir/$subject"
    mkdir -p "$output_dir"

    start_time=$(date +%s.%N)

    apptainer exec --nv --userns \
        --bind "$t1_dir":/input_t1 \
        --bind "$output_dir":/output \
        --bind "$freesurfer_license":/license.txt \
        "$fastsurfer_container" \
        bash /fastsurfer/run_fastsurfer.sh \
        --sid "${subject}_T1_brain_mask" \
        --sd /output \
        --t1 "/input_t1/$(basename "$t1_file")" \
        --fs_license /license.txt \
        --parallel --3T \
        --seg_only


    end_time=$(date +%s.%N)
    processing_time=$(echo "$end_time - $start_time" | bc)

    echo "Processing time for $subject: $processing_time seconds"

done


echo "--- End processing"

# Convert the FastSurfer brain mask from MGZ to NIfTI (native T1 space)

export FREESURFER_HOME=/usr/local/freesurfer
source $FREESURFER_HOME/SetUpFreeSurfer.sh
output_base_dir=/path/to/your/project_root/external_data/CS-DSI/data_preprocessing_AP/T1org_mask

echo "---Start conversion of mgz to nii.gz---"

for mgz_file in "$output_base_dir"/*/*/mri/mask.mgz; do
    subject=$(basename "$(dirname "$(dirname "$mgz_file")")")
    nii_file="${mgz_file%.mgz}.nii.gz"
    mri_convert "$mgz_file" "$nii_file"
    echo "Converted $mgz_file to $nii_file"
done

echo "---End conversion of mgz to nii.gz---"


# Convert the FastSurfer T1 (orig_nu) from MGZ to NIfTI (native T1 space)

export FREESURFER_HOME=/usr/local/freesurfer
source $FREESURFER_HOME/SetUpFreeSurfer.sh
output_base_dir=/path/to/your/project_root/external_data/CS-DSI/data_preprocessing_AP/T1org_mask

echo "---Start conversion of mgz to nii.gz---"

for mgz_file in "$output_base_dir"/*/*/mri/orig_nu.mgz; do
    subject=$(basename "$(dirname "$(dirname "$mgz_file")")")
    nii_file="${mgz_file%.mgz}.nii.gz"
    mri_convert "$mgz_file" "$nii_file"
    echo "Converted $mgz_file to $nii_file"
done

echo "---End conversion of mgz to nii.gz---"


# 3) Dilate the T1 brain mask in native T1 space (14 fslmaths -dilM passes).


T1org_mask="/path/to/your/project_root/external_data/CS-DSI/data_preprocessing_AP/T1org_mask"
T1org_dilated_mask="/path/to/your/project_root/external_data/CS-DSI/data_preprocessing_AP/T1org_dilated_mask"
mkdir -p "$T1org_dilated_mask"
echo "Starting mask dilation" 

for subject_dir in "$T1org_mask"/sub-*/sub-*_T1_brain_mask/mri; do
    echo "Processing subject_dir: $subject_dir"

    if [ ! -d "$subject_dir" ]; then
        echo "  Not a directory, skip"
        continue
    fi

    mask_file="$subject_dir/mask.nii.gz"
    if [ ! -f "$mask_file" ]; then
        echo "  No mask.nii.gz in $subject_dir, skip"
        continue
    fi

    subj_folder=$(basename "$(dirname "$subject_dir")")
    out_dir="$T1org_dilated_mask/$subj_folder"
    mkdir -p "$out_dir"

    dilated_mask_file="$out_dir/${subj_folder}_mask_dil14.nii.gz"

    echo "  mask : $mask_file"
    echo "  out  : $dilated_mask_file"

    fslmaths "$mask_file" -dilM -dilM -dilM -dilM -dilM -dilM -dilM -dilM -dilM -dilM -dilM -dilM -dilM -dilM -bin "$dilated_mask_file"

    echo "Done for $subj_folder"
    echo
done

echo "All done"


# 4) Rigid registration of the T1 to the distorted b0 with FLIRT (b0 as reference)


b0_CSDSI_NIMHspace="/path/to/your/project_root/external_data/CS-DSI/data_preprocessing_AP/b0_CSDSI_NIMHspace"
T1_fastsurfer="/path/to/your/project_root/external_data/CS-DSI/data_preprocessing_AP/T1org_mask"
output_dir="/path/to/your/project_root/external_data/CS-DSI/data_preprocessing_AP/rigid_T1fastsurfer_b0NS"

mkdir -p "$output_dir"

for subj_dir in "$T1_fastsurfer"/sub-*; do
    subj=$(basename "$subj_dir")

    echo "Processing $subj"

    t1_file=$(find "$subj_dir"/sub-*_T1_brain_mask/mri -maxdepth 1 -type f -name "orig_nu.nii.gz" | head -n 1)

    if [ -z "$t1_file" ]; then
        echo " No T1 image found for $subj : skip"
        continue
    fi

    echo "Found T1: $t1_file"

    b0_file="$b0_CSDSI_NIMHspace/${subj}_AP_b0_NIMHspace.nii.gz"

    if [ ! -f "$b0_file" ]; then
        echo " b0 file not found for $subj: $b0_file : skip"
        continue
    fi

    echo "Using b0 reference: $b0_file"

    out_img="$output_dir/${subj}_rigid_T1fastsurfer_b0NS.nii.gz"
    out_mat="$output_dir/${subj}_rigid_T1fastsurfer_b0NS.mat"

    echo " Output registered T1: $out_img"
    echo " Output transform mat: $out_mat"

    flirt \
      -in "$t1_file" \
      -ref "$b0_file" \
      -out "$out_img" \
      -omat "$out_mat" \
      -dof 6

    echo " Finished registration for $subj"
    echo
done

echo " All done "


# 5) Transform the dilated T1 mask to b0 space with the FLIRT matrix (output: d_t1mask_b0space_t1fs)

mat_fastsurfer_folder="/path/to/your/project_root/external_data/CS-DSI/data_preprocessing_AP/rigid_T1fastsurfer_b0NS"
T1org_dilated_mask="/path/to/your/project_root/external_data/CS-DSI/data_preprocessing_AP/T1org_dilated_mask"
b0_CSDSI_NIMHspace="/path/to/your/project_root/external_data/CS-DSI/data_preprocessing_AP/b0_CSDSI_NIMHspace"
d_t1mask_b0space_t1fs="/path/to/your/project_root/external_data/CS-DSI/data_preprocessing_AP/d_t1mask_b0space_t1fs"

mkdir -p "$d_t1mask_b0space_t1fs"

for subj_dir in "$T1org_dilated_mask"/sub-*_T1_brain_mask; do
    [ -d "$subj_dir" ] || continue

    subj_folder=$(basename "$subj_dir")          
    subj=${subj_folder%%_T1_brain_mask}    

    echo "Subject: $subj"

    mask_file="$subj_dir/${subj_folder}_mask_dil14.nii.gz"
    if [ ! -f "$mask_file" ]; then
        echo " Dilated mask not found: $mask_file  : skip"
        continue
    fi
    echo "  Dilated T1 mask: $mask_file"

    b0_file="$b0_CSDSI_NIMHspace/${subj}_AP_b0_NIMHspace.nii.gz"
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

    flirt \
      -in "$mask_file" \
      -ref "$b0_file" \
      -init "$mat_file" \
      -applyxfm \
      -interp nearestneighbour \
      -out "$out_mask"

    echo " Finished $subj"
    
done

echo "All done"


# 6) Apply the dilated T1 mask in b0 space to the FastSurfer T1 (orig-nu.nifti) and the b0
# Apply the mask to the T1 in b0 space and to the b0 (outputs: T1_masked, b0_masked)


b0_CSDSI_NIMHspace="/path/to/your/project_root/external_data/CS-DSI/data_preprocessing_AP/b0_CSDSI_NIMHspace"
T1_in_b0_dir="/path/to/your/project_root/external_data/CS-DSI/data_preprocessing_AP/rigid_T1fastsurfer_b0NS"
mask_dir="/path/to/your/project_root/external_data/CS-DSI/data_preprocessing_AP/d_t1mask_b0space_t1fs"

out_T1_masked="/path/to/your/project_root/external_data/CS-DSI/data_preprocessing_AP/T1_masked"
out_b0_masked="/path/to/your/project_root/external_data/CS-DSI/data_preprocessing_AP/b0_masked"

mkdir -p "$out_T1_masked" "$out_b0_masked"

echo "Start applying b0-space mask to T1-in-b0 and b0_CSDSI_NIMHspace"

for b0_file in "$b0_CSDSI_NIMHspace"/sub-*_AP_b0_NIMHspace.nii.gz; do
    b0_base=$(basename "$b0_file")
    subj=${b0_base%%_AP_b0_NIMHspace.nii.gz}   # sub-*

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

echo "All done."


# 7) Non-dilated T1 mask in b0 space, used for MI and b0 MSE evaluation (the dilated mask from step 5 is used for the VDM)
# Transform the non-dilated T1 mask (step 2) to b0 space with the FLIRT matrix from step 4 (output: t1mask_b0space_t1fs)

mat_fastsurfer_folder="/path/to/your/project_root/external_data/CS-DSI/data_preprocessing_AP/rigid_T1fastsurfer_b0NS" 
T1org_mask="/path/to/your/project_root/external_data/CS-DSI/data_preprocessing_AP/T1org_mask"
b0_CSDSI_NIMHspace="/path/to/your/project_root/external_data/CS-DSI/data_preprocessing_AP/b0_CSDSI_NIMHspace" 
t1mask_b0space_t1fs="/path/to/your/project_root/external_data/CS-DSI/data_preprocessing_AP/t1mask_b0space_t1fs"

mkdir -p "$t1mask_b0space_t1fs"

for subj_dir in "$T1org_mask"/*/*_T1_brain_mask; do
    [ -d "$subj_dir" ] || continue

    subj_folder=$(basename "$subj_dir")          
    subj=${subj_folder%%_T1_brain_mask}    

    echo "Subject: $subj"

    mask_file="$subj_dir/mri/mask.nii.gz"
    if [ ! -f "$mask_file" ]; then
        echo "  mask not found: $mask_file  : skip"
        continue
    fi
    echo "   T1 mask: $mask_file"

    b0_file="$b0_CSDSI_NIMHspace/${subj}_AP_b0_NIMHspace.nii.gz" 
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

    flirt \
      -in "$mask_file" \
      -ref "$b0_file" \
      -init "$mat_file" \
      -applyxfm \
      -interp nearestneighbour \
      -out "$out_mask"

    echo " Finished $subj"
    
done

echo "Stage completed."
