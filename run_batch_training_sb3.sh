#!/bin/bash
set -e # Exit on error

# Configuration
NUM_ENVS=64
MAX_ITERATIONS=1500 # Match original training volume (1500 iters * 4 batches)
COMMON_ARGS="--num_envs $NUM_ENVS --headless --enable_cameras --max_iterations $MAX_ITERATIONS"

echo "=================================================="
echo "Starting GenNBV Batch Training (Total 256 Scenes)"
echo "=================================================="

# Function to log time
log_time() {
    local batch_name=$1
    local start_time=$2
    local end_time=$3
    local duration=$((end_time - start_time))
    echo "[INFO] $batch_name took $duration seconds."
    echo "$(date): $batch_name took $duration seconds." >> batch_timing_log.txt
}

# Batch 1: Scenes 0-63
echo "[Batch 1] Training scenes 0-63..."
START_B1=$(date +%s)
/workspace/isaaclab/_isaac_sim/python.sh gennbv_lab/train_sb3.py $COMMON_ARGS --scene_offset 0 --experiment_name batch1
END_B1=$(date +%s)
log_time "Batch 1" $START_B1 $END_B1

# Batch 2: Scenes 64-127 (Load from Batch 1)
echo "[Batch 2] Training scenes 64-127 (Loading from Batch 1)..."
# Find the latest run folder in logs/batch1
LATEST_RUN_B1=$(ls -t logs/batch1 | head -n 1)
MODEL_PATH_B1="/workspace/GenNBV/logs/batch1/$LATEST_RUN_B1/final_model.zip"
echo "Loading from $MODEL_PATH_B1"
START_B2=$(date +%s)
/workspace/isaaclab/_isaac_sim/python.sh gennbv_lab/train_sb3.py $COMMON_ARGS --scene_offset 64 --experiment_name batch2 --load_run "$MODEL_PATH_B1" --checkpoint -1
END_B2=$(date +%s)
log_time "Batch 2" $START_B2 $END_B2

# Batch 3: Scenes 128-191 (Load from Batch 2)
echo "[Batch 3] Training scenes 128-191 (Loading from Batch 2)..."
LATEST_RUN_B2=$(ls -t logs/batch2 | head -n 1)
MODEL_PATH_B2="/workspace/GenNBV/logs/batch2/$LATEST_RUN_B2/final_model.zip"
echo "Loading from $MODEL_PATH_B2"
START_B3=$(date +%s)
/workspace/isaaclab/_isaac_sim/python.sh gennbv_lab/train_sb3.py $COMMON_ARGS --scene_offset 128 --experiment_name batch3 --load_run "$MODEL_PATH_B2" --checkpoint -1
END_B3=$(date +%s)
log_time "Batch 3" $START_B3 $END_B3

# Batch 4: Scenes 192-255 (Load from Batch 3)
echo "[Batch 4] Training scenes 192-255 (Loading from Batch 3)..."
LATEST_RUN_B3=$(ls -t logs/batch3 | head -n 1)
MODEL_PATH_B3="/workspace/GenNBV/logs/batch3/$LATEST_RUN_B3/final_model.zip"
echo "Loading from $MODEL_PATH_B3"
START_B4=$(date +%s)
/workspace/isaaclab/_isaac_sim/python.sh gennbv_lab/train_sb3.py $COMMON_ARGS --scene_offset 192 --experiment_name batch4 --load_run "$MODEL_PATH_B3" --checkpoint -1
END_B4=$(date +%s)
log_time "Batch 4" $START_B4 $END_B4

echo "=================================================="
echo "Batch Training Complete!"
echo "Final model saved in logs/batch4"
echo "Timing log saved to batch_timing_log.txt"
echo "=================================================="
