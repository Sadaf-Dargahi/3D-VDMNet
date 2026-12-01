#!/usr/bin/env bash
# Select MASSIVE b0, b500, and b1000 volumes for the first eight sessions.


set -euo pipefail

MASSIVE_DIR="/path/to/your/project_root/external_data/MASSIVE/MASSIVE_data"

DTIRAW="$MASSIVE_DIR/DTIraw"

BMAT="$MASSIVE_DIR/bmatfiles"

OUTROOT="/path/to/your/project_root/results/EDDY/external/MASSIVE/DWI_selected_MASSIVE"

FSLSELECTVOLS="/path/to/your/fsl/bin/fslselectvols"

mkdir -p "$OUTROOT"


for SES in {1..8}; do

    BASE="S${SES}-Pp"

    SES2=$(printf "%02d" "$SES")

    echo ""
    echo "======================================================"
    echo "Processing $BASE"
    echo "======================================================"


    DWI="$DTIRAW/${BASE}.nii"

    # Use nominal b-values only to identify b0, b500, and b1000 volumes.
    IMPOSED_BVAL="$BMAT/imposed/${BASE}.bval"

    # Use gradient information from the "true" b-matrix files for the outputs.
    TRUE_BVAL="$BMAT/true/${BASE}.bval"
    TRUE_BVEC="$BMAT/true/${BASE}.bvec"


    OUTDIR="$OUTROOT/sub_${SES2}"

    mkdir -p "$OUTDIR"

    OUT_DWI="$OUTDIR/${BASE}_b0-b500-b1000.nii.gz"

    OUT_BVAL="$OUTDIR/${BASE}_b0-b500-b1000.bval"

    OUT_BVEC="$OUTDIR/${BASE}_b0-b500-b1000.bvec"

    IDXFILE="$OUTDIR/${BASE}_b0-b500-b1000_indices.txt"


    for f in \
        "$DWI" \
        "$IMPOSED_BVAL" \
        "$TRUE_BVAL" \
        "$TRUE_BVEC"
    do
        if [[ ! -s "$f" ]]; then
            echo "ERROR: Missing file:"
            echo "$f"
            exit 1
        fi
    done


    python <<PY

import numpy as np

imposed_bval_file = "$IMPOSED_BVAL"
true_bval_file = "$TRUE_BVAL"
true_bvec_file = "$TRUE_BVEC"

idx_file = "$IDXFILE"
out_bval_file = "$OUT_BVAL"
out_bvec_file = "$OUT_BVEC"


# Read nominal b-values.

nominal = np.loadtxt(imposed_bval_file)
nominal = np.asarray(nominal).reshape(-1)

true_bval = np.loadtxt(true_bval_file)
true_bval = np.asarray(true_bval).reshape(-1)

true_bvec = np.loadtxt(true_bvec_file)


if nominal.size != 120:
    raise RuntimeError(
        f"Expected 120 imposed bvals, found {nominal.size}"
    )

if true_bval.size != 120:
    raise RuntimeError(
        f"Expected 120 true bvals, found {true_bval.size}"
    )


# Normalize b-vector orientation to 3 x N.

if true_bvec.shape == (120, 3):
    true_bvec = true_bvec.T

if true_bvec.shape != (3, 120):
    raise RuntimeError(
        f"Unexpected bvec shape: {true_bvec.shape}"
    )


# Retain nominal b = 0, 500, and 1000 s/mm^2 shells.
# np.isclose accommodates small numeric differences while preserving volume order.

keep = (
    np.isclose(nominal, 0, atol=1)
    | np.isclose(nominal, 500, atol=1)
    | np.isclose(nominal, 1000, atol=1)
)

idx = np.flatnonzero(keep)


# Save zero-based volume indices for fslselectvols.

np.savetxt(
    idx_file,
    idx,
    fmt="%d"
)


# Select the corresponding b-values and b-vectors from the "true" files.

selected_bval = true_bval[idx]

selected_bvec = true_bvec[:, idx]


np.savetxt(
    out_bval_file,
    selected_bval[None, :],
    fmt="%.8f"
)

np.savetxt(
    out_bvec_file,
    selected_bvec,
    fmt="%.10f"
)


print("Selected volumes:", len(idx))

unique, counts = np.unique(nominal[idx], return_counts=True)

print("Nominal shell counts:")

for b, n in zip(unique, counts):
    print(f"  b={b:g}: {n}")

print("First selected indices:")
print(idx[:20])

PY


    VOLS=$(paste -sd, "$IDXFILE")


    "$FSLSELECTVOLS" \
        --in="$DWI" \
        --out="$OUT_DWI" \
        --vols="$VOLS"


    NVOL=$(fslnvols "$OUT_DWI")

    NBVAL=$(wc -w < "$OUT_BVAL")

    NBVEC=$(awk 'NR==1 {print NF}' "$OUT_BVEC")


    echo ""
    echo "QC:"
    echo "DWI volumes : $NVOL"
    echo "bvals       : $NBVAL"
    echo "bvecs       : $NBVEC"


    if [[ "$NVOL" -ne "$NBVAL" ]] ||
       [[ "$NVOL" -ne "$NBVEC" ]]; then

        echo "ERROR: Gradient count mismatch!"
        exit 1

    fi


    echo ""
    echo "Created:"
    echo "$OUT_DWI"
    echo "$OUT_BVAL"
    echo "$OUT_BVEC"

done


echo ""
echo "======================================================"
echo "All MASSIVE sessions completed."
echo "======================================================"
