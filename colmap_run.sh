#!/usr/bin/env bash
set -euo pipefail

# -------- SETTINGS --------
PROJECT_DIR="$(pwd)"          # run this script from your project root
IMAGES_DIR="$PROJECT_DIR/frames"     # your extracted frames (PNG/JPG)
DB_PATH="$PROJECT_DIR/database.db"
SPARSE_DIR="$PROJECT_DIR/colmap_sparse"
DENSE_DIR="$PROJECT_DIR/colmap_dense"

# Create/clean outputs
rm -f "$DB_PATH"
mkdir -p "$SPARSE_DIR" "$DENSE_DIR"

echo "=== COLMAP: Feature extraction ==="
colmap feature_extractor \
  --database_path "$DB_PATH" \
  --image_path "$IMAGES_DIR" \
  --ImageReader.single_camera 1 \
  --ImageReader.default_focal_length_factor 1.2 \
  --SiftExtraction.max_image_size 2000 \
  --SiftExtraction.use_gpu 0   # set to 1 if you have a supported GPU

echo "=== COLMAP: Sequential matching (for video) ==="
colmap sequential_matcher \
  --database_path "$DB_PATH" \
  --SequentialMatching.overlap 5 \
  --SequentialMatching.quadratic_overlap 1 \
  --SiftMatching.use_gpu 0     # set to 1 if you have a supported GPU

echo "=== COLMAP: Sparse reconstruction (mapper) ==="
colmap mapper \
  --database_path "$DB_PATH" \
  --image_path "$IMAGES_DIR" \
  --output_path "$SPARSE_DIR" \
  --Mapper.ba_global_max_num_iterations 50 \
  --Mapper.tri_min_angle 4

# The mapper usually writes into $SPARSE_DIR/0 (or 1, 2 if multiple models).
MODEL_DIR="$(ls -d "$SPARSE_DIR"/*/ | head -n 1)"
echo "Model directory: $MODEL_DIR"

echo "=== Export sparse to PLY and TXT ==="
colmap model_converter \
  --input_path "$MODEL_DIR" \
  --output_path "$SPARSE_DIR/sparse.ply" \
  --output_type PLY

colmap model_converter \
  --input_path "$MODEL_DIR" \
  --output_path "$SPARSE_DIR/text" \
  --output_type TXT

echo "=== (Optional) Prepare for dense ==="
colmap image_undistorter \
  --image_path "$IMAGES_DIR" \
  --input_path "$MODEL_DIR" \
  --output_path "$DENSE_DIR" \
  --output_type COLMAP \
  --max_image_size 2000

echo "=== (Optional) Dense stereo ==="
colmap patch_match_stereo \
  --workspace_path "$DENSE_DIR" \
  --workspace_format COLMAP \
  --PatchMatchStereo.geom_consistency true

echo "=== (Optional) Dense fusion ==="
colmap stereo_fusion \
  --workspace_path "$DENSE_DIR" \
  --workspace_format COLMAP \
  --input_type geometrically_consistent \
  --output_path "$DENSE_DIR/fused.ply"

echo "=== Done ==="
echo "Sparse model: $SPARSE_DIR/sparse.ply  (and TXT in $SPARSE_DIR/text)"
echo "Dense model:  $DENSE_DIR/fused.ply (if dense steps ran)"