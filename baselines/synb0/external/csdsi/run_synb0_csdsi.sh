#!/usr/bin/env bash
# Synb0-DisCo input preparation and execution for CS-DSI.
# Configure the checkout and cohort paths before running individual stages.

docker --version

git clone https://github.com/MASILab/Synb0-DISCO.git
cd Synb0-DISCO
mkdir -p INPUTS OUTPUTS

# Workflow implementation: Sedigheh Dargahi.
# Prepare b0 and T1 inputs for Synb0-DisCo.

# Extract the effective AP b0 from the source-labelled PA fmap file.


parent_directory='/path/to/your/raw_data/ds004737'

output_directory='/path/to/your/project_root/external_data/CS-DSI/synb0/AP_b0csdsi'

for subject_directory in "$parent_directory"/sub-*; do
    echo "Found subject directory: $subject_directory"
    subject_name=$(basename "$subject_directory")
    echo "Subject name is: $subject_name"

    dwi_file="${subject_directory}/ses-1/fmap/${subject_name}_ses-1_dir-PA_epi.nii.gz"

    if [ -f "$dwi_file" ]; then
        echo "Found: $dwi_file"
        
        mkdir -p "${output_directory}/${subject_name}"
        
        fslroi "$dwi_file" "${output_directory}/${subject_name}/${subject_name}_AP_b0csdsi.nii.gz" 0 1
        
        echo "Extracted b0 : ${output_directory}/${subject_name}/${subject_name}_AP_b0csdsi.nii.gz"
    else
        echo "DWI file not found for $subject_name: $dwi_file"
    fi
done

echo "Done extracting b0 for all subjects."


# Resample the AP b0 to the NIMH grid with FLIRT


b0_NIMH_reference=/path/to/your/project_root/train_data/NIMH/data_preprocessing_AP/b0_masked/AP_sub-REFERENCE_SUBJECT_ID_b0_masked.nii.gz
b0_CSDSI_input=/path/to/your/project_root/external_data/CS-DSI/synb0/AP_b0csdsi
b0_CSDSI_output=/path/to/your/project_root/external_data/CS-DSI/synb0/INPUTS

mkdir -p "$b0_CSDSI_output"

for b0_CSDSI in "$b0_CSDSI_input"/sub-*/sub-*_AP_b0csdsi.nii.gz; do
    subject_name=$(basename "$b0_CSDSI" _AP_b0csdsi.nii.gz)
    if [ -e "$b0_CSDSI" ]; then
        mkdir -p "$b0_CSDSI_output/${subject_name}"  
        flirt -in "$b0_CSDSI" \
              -ref "$b0_NIMH_reference" \
              -out "$b0_CSDSI_output/${subject_name}/b0.nii.gz" \
              -applyxfm
    else
        echo "b0_CSDSI file not found: $b0_CSDSI"
    fi
done


input_dir=/path/to/your/raw_data/ds004737
output_base_dir=/path/to/your/project_root/external_data/CS-DSI/synb0/INPUTS

echo "Searching for T1 images in: $input_dir"

shopt -s nullglob

for anat_dir in "$input_dir"/sub-*/ses-1/anat; do
    [ -d "$anat_dir" ] || continue

    subject_folder=$(basename "$(dirname "$(dirname "$anat_dir")")")
    echo "-----------------------------------------"
    echo "Found anat directory for subject: $subject_folder"

    t1_candidates=( "$anat_dir"/*_T1w.nii.gz )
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

echo "Done collecting T1 images!"

       
# Run Synb0-DisCo.

# Configure FREESURFER_LICENSE with the local FreeSurfer license path.
# `--notopup` defers TOPUP to the study wrapper; omit `--stripped` so the
# container performs T1 skull stripping. Supply the configured acqparams file.


INPUTS=/path/to/your/project_root/external_data/CS-DSI/synb0/INPUTS
OUTPUTS=/path/to/your/project_root/external_data/CS-DSI/synb0/OUTPUTS
FREESURFER_LICENSE=/path/to/your/freesurfer/license.txt

for subject_directory in "$INPUTS"/sub-*; do
    [ -d "$subject_directory" ] || continue
    subject_name=$(basename "$subject_directory")

    echo "Subject: $subject_name"
    echo "  Host INPUTS dir : $subject_directory"
    echo "  Host OUTPUTS dir: $OUTPUTS/$subject_name"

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

    echo "Done processing $subject_name"
done

echo "All subjects processed!"


OUTPUTS=/path/to/your/project_root/external_data/CS-DSI/synb0/OUTPUTS

for subject_directory in "$OUTPUTS"/sub-*; do

    [ -d "$subject_directory" ] || continue

    echo "Processing subject directory: $subject_directory"

    subject_name=$(basename "$subject_directory")
    echo "Subject name: $subject_name"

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

echo "All subjects stacked successfully!"


# Run TOPUP on the merged distorted and synthetic b0, using the acquisition-parameter file


b0_all_file=/path/to/your/project_root/external_data/CS-DSI/synb0/OUTPUTS
acq_params_file="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)/configs/topup/acq_params_synb0.txt"
topup_output_dir=/path/to/your/project_root/external_data/CS-DSI/synb0/Synb0_TOPUP_FM
config_file="b02b0.cnf"

for subject_directory in "$b0_all_file"/sub-*; do

    [ -d "$subject_directory" ] || continue

    echo "Processing subject directory: $subject_directory"

    subject_name=$(basename "$subject_directory")
    echo "Subject name: $subject_name"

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

echo "All subjects processed successfully!"


