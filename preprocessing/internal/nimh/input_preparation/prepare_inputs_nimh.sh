#!/usr/bin/env bash
# NIMH-HV preprocessing: extract b0, rigidly register and resample T1 to b0,
# then apply the dilated T1 mask to both b0 and T1 for the Python pipeline.


# 1) Extract the b0 with fslroi

parent_directory="/path/to/your/raw_data/NIMH"
output_directory="/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/extractingb0"

for subject_directory in "$parent_directory"/sub-*; do
    subject_name=$(basename "$subject_directory")

    dwi_file="$subject_directory/ses-01/dwi/${subject_name}_ses-01_dir-flipped_dwi.nii.gz"

    if [ -e "$dwi_file" ]; then

        fslroi "$dwi_file" "$output_directory/${subject_name}_AP_b0.nii.gz" 0 1
    else
        echo "DWI file not found: $dwi_file"
    fi
done


# 2) Rigid registration of the T1 to the distorted b0 with FLIRT (b0 as reference)


b0_org="/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/extractingb0"
T1_org="/path/to/your/raw_data/NIMH"
output_dir="/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/rigid_T1org_b0org"

mkdir -p "$output_dir"

echo "b0_org     = $b0_org"
echo "T1_org     = $T1_org"
echo "output_dir = $output_dir"
echo " Start rigid registration original T1 to distorted b0 "

for subj_dir in "$T1_org"/sub-*; do
    subj=$(basename "$subj_dir")

    echo "Processing $subj"

    t1_file=$(find "$subj_dir"/ses-*/anat -maxdepth 1 -type f -name "*rec-SCIC_T1w.nii.gz" | head -n 1)

    if [ -z "$t1_file" ]; then
        echo " No T1 image (*rec-SCIC_T1w.nii.gz) found for $subj : skip"
        continue
    fi

    echo "Found T1: $t1_file"

    b0_file="$b0_org/${subj}_AP_b0.nii.gz"

    if [ ! -f "$b0_file" ]; then
        echo " b0 file not found for $subj: $b0_file : skip"
        continue
    fi

    echo "Using b0 reference: $b0_file"

    out_img="$output_dir/${subj}_rigid_T1org_b0org.nii.gz"
    out_mat="$output_dir/${subj}_rigid_T1org_b0org.mat"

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


# 3) Create a T1 brain mask with FastSurfer (seg_only)


input_dir="/path/to/your/raw_data/NIMH"
output_base_dir="/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/T1org_mask"

echo "Start container from fastsurfer_gpu.sif" 

find "$input_dir" -type d -name "sub-*" -exec sh -c '
    for subject_dir in "$0"/ses-*/anat/; do
        echo "Processing subject_dir: $subject_dir"

        if [ ! -d "$subject_dir" ]; then
            echo "No anat directory found. Skipping..."
            continue
        fi

        subject=$(basename "$(dirname "$(dirname "$subject_dir")")")
        echo "Processing subject: $subject"

        t1_file=$(find "$subject_dir" -name "*rec-SCIC_T1w.nii.gz")
        
        if [ -z "$t1_file" ]; then
            echo "No T1 image found for $subject. Skipping..."
            continue
        fi

        echo "T1 file found: $t1_file"

        output_dir="$1/$subject"
        mkdir -p "$output_dir"

        start_time=$(date +%s.%N)

        apptainer exec --nv \
            --no-home \
            --bind "$subject_dir":/input \
            --bind "$output_dir":/output \
            --bind /path/to/your/freesurfer/license.txt:/fs_license \
            /path/to/your/fastsurfer-gpu.sif \
            bash /fastsurfer/run_fastsurfer.sh --sid "${subject}_T1_brain_mask" \
            --sd /output \
            --t1 "/input/$(basename "$t1_file")" \
            --fs_license /fs_license \
            --parallel --3T \
            --seg_only

        end_time=$(date +%s.%N)
        processing_time=$(echo "$end_time - $start_time" | bc)

        echo "Processing time for $subject: $processing_time seconds"

    done
' {} "$output_base_dir" \;

echo "---End container from fastsurfer_gpu.sif"


# Convert the FastSurfer brain mask from MGZ to NIfTI (native T1 space)


output_base_dir="/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/T1org_mask"

echo "---Start conversion of mgz to nii.gz---"

for mgz_file in "$output_base_dir"/*/*/mri/mask.mgz; do
    subject=$(basename "$(dirname "$(dirname "$mgz_file")")")
    nii_file="$output_base_dir/$subject/${subject}_mask.nii.gz"
    mri_convert "$mgz_file" "$nii_file"
    echo "Converted $mgz_file to $nii_file"
done

echo "---End conversion of mgz to nii.gz---"


# 4) Dilate the T1 brain mask in native T1 space (18 fslmaths -dilM passes;
# 10 passes were insufficient and 14 were insufficient for some subjects).


T1org_mask="/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/T1org_mask"
T1org_dilated_mask="/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/T1org_dilated_mask"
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

    dilated_mask_file="$out_dir/${subj_folder}_mask_dil18.nii.gz"

    echo "  mask : $mask_file"
    echo "  out  : $dilated_mask_file"

    fslmaths "$mask_file" -dilM -dilM -dilM -dilM -dilM -dilM -dilM -dilM -dilM -dilM -dilM -dilM -dilM -dilM -dilM -dilM -dilM -dilM -bin "$dilated_mask_file"

    echo "Done for $subj_folder"
    echo
done

echo "All done"

# Disabled alternative retained for methodological context; this route was not used.
# 5) Transform the dilated T1 mask to b0 space with the FLIRT matrix (output: d_t1mask_b0space)

mat_folder="/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/rigid_T1org_b0org"
T1org_dilated_mask="/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/T1org_dilated_mask"
b0_org="/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/extractingb0"
d_t1mask_b0space="/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/d_t1mask_b0space"

mkdir -p "$d_t1mask_b0space"

for subj_dir in "$T1org_dilated_mask"/sub-*_T1_brain_mask; do
    [ -d "$subj_dir" ] || continue

    subj_folder=$(basename "$subj_dir")          
    subj=${subj_folder%%_T1_brain_mask}    

    echo "Subject: $subj"

    mask_file="$subj_dir/${subj_folder}_mask_dil18.nii.gz"
    if [ ! -f "$mask_file" ]; then
        echo " Dilated mask not found: $mask_file  : skip"
        continue
    fi
    echo "  Dilated T1 mask: $mask_file"

    b0_file="$b0_org/${subj}_AP_b0.nii.gz"
    if [ ! -f "$b0_file" ]; then
        echo " b0 file not found: $b0_file  : skip"
        continue
    fi
    echo "  b0 reference:    $b0_file"

    mat_file="$mat_folder/${subj}_rigid_T1org_b0org.mat"
    if [ ! -f "$mat_file" ]; then
        echo "  Matrix not found: $mat_file  : skip"
        continue
    fi
    echo "  Transform:       $mat_file"

    out_mask="$d_t1mask_b0space/AP_${subj}_d_t1mask_b0space.nii.gz"
    echo "  Output mask:     $out_mask"

    flirt \
      -in "$mask_file" \
      -ref "$b0_file" \
      -init "$mat_file" \
      -applyxfm \
      -out "$out_mask"

    echo " Finished $subj"
    
done

echo "All done"

# Rigidly register the FastSurfer T1 image to the distorted b0 (b0 reference).


b0_org="/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/extractingb0"
T1_fastsurfer="/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/T1org_mask"
output_dir="/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/rigid_T1fastsurfer_b0org"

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

    b0_file="$b0_org/${subj}_AP_b0.nii.gz"

    if [ ! -f "$b0_file" ]; then
        echo " b0 file not found for $subj: $b0_file : skip"
        continue
    fi

    echo "Using b0 reference: $b0_file"

    out_img="$output_dir/${subj}_rigid_T1fastsurfer_b0org.nii.gz"
    out_mat="$output_dir/${subj}_rigid_T1fastsurfer_b0org.mat"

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

# Transform the dilated T1 mask to b0 space with the FLIRT matrix.

mat_fastsurfer_folder="/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/rigid_T1fastsurfer_b0org"
T1org_dilated_mask="/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/T1org_dilated_mask"
b0_org="/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/extractingb0"
d_t1mask_b0space_t1fs="/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/d_t1mask_b0space_t1fs"

mkdir -p "$d_t1mask_b0space_t1fs"

for subj_dir in "$T1org_dilated_mask"/sub-*_T1_brain_mask; do
    [ -d "$subj_dir" ] || continue

    subj_folder=$(basename "$subj_dir")          
    subj=${subj_folder%%_T1_brain_mask}    

    echo "Subject: $subj"

    mask_file="$subj_dir/${subj_folder}_mask_dil18.nii.gz"
    if [ ! -f "$mask_file" ]; then
        echo " Dilated mask not found: $mask_file  : skip"
        continue
    fi
    echo "  Dilated T1 mask: $mask_file"

    b0_file="$b0_org/${subj}_AP_b0.nii.gz"
    if [ ! -f "$b0_file" ]; then
        echo " b0 file not found: $b0_file  : skip"
        continue
    fi
    echo "  b0 reference:    $b0_file"

    mat_file="$mat_fastsurfer_folder/${subj}_rigid_T1fastsurfer_b0org.mat"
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


b0_org="/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/extractingb0"
T1_in_b0_dir="/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/rigid_T1fastsurfer_b0org"
mask_dir="/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/d_t1mask_b0space_t1fs"

out_T1_masked="/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/T1_masked"
out_b0_masked="/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/b0_masked"

mkdir -p "$out_T1_masked" "$out_b0_masked"

echo "Start applying b0-space mask to T1-in-b0 and b0 org"

for b0_file in "$b0_org"/sub-*_AP_b0.nii.gz; do
    b0_base=$(basename "$b0_file")
    subj=${b0_base%%_AP_b0.nii.gz}   # sub-*

    echo "Processing $subj"

    T1_file="$T1_in_b0_dir/${subj}_rigid_T1fastsurfer_b0org.nii.gz"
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

mat_fastsurfer_folder="/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/rigid_T1fastsurfer_b0org" 
T1org_mask_="/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/T1org_mask"
b0_org="/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/extractingb0" 
t1mask_b0space_t1fs="/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/t1mask_b0space_t1fs"

mkdir -p "$t1mask_b0space_t1fs"

for subj_dir in "$T1org_mask_"/*/*_T1_brain_mask; do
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

    b0_file="$b0_org/${subj}_AP_b0.nii.gz"
    if [ ! -f "$b0_file" ]; then
        echo " b0 file not found: $b0_file  : skip"
        continue
    fi
    echo "  b0 reference:    $b0_file"

    mat_file="$mat_fastsurfer_folder/${subj}_rigid_T1fastsurfer_b0org.mat" 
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
