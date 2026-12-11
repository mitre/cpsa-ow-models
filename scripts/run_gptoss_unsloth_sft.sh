#!/bin/bash
# © 2026 The MITRE Corporation. All Rights Reserved.

#SBATCH --time 39:30:00
#SBATCH --cpus-per-task=10
#SBATCH --mem 30G # MB by default
#SBATCH --gres=gpu:1
echo "Supervised fine-tuning GPT-OSS for CPSA"
timestamp=$(date +"%Y-%m-%d_%H-%M-%S")
echo "Current timestamp: $timestamp"
PROJECT_DIR="$(cd -- "$(dirname $(dirname -- "${BASH_SOURCE[0]}"))" &> /dev/null && pwd)"

echo $PROJECT_DIR
cd $PROJECT_DIR
uv --version
# Define a cleanup function to kill background processes
cleanup() {
    echo "Stopping MLflow server (PID $MLFLOW_PID)..."
    kill "$MLFLOW_PID"
    echo "Cleanup complete."
}
MLFLOW_TMPDIR="$HOME/mlflow/tmp"
TMPDIR="$MLFLOW_TMPDIR"
TEMP="$MLFLOW_TMPDIR"
TMP="$MLFLOW_TMPDIR"

MLFLOW_PORT=5011

# Trap the EXIT signal to run the cleanup function automatically when the script ends
trap cleanup EXIT
# Start the MLflow server in the background
# The "mlflow server" command starts the UI and tracking server
# Assume that MLFlow is available in the same virtual environment
uv run --python .venv-gptoss-sft/bin/python mlflow server --host 0.0.0.0 --port $MLFLOW_PORT --backend-store-uri sqlite:///mlflow-gptoss-sft.db &
# Capture the Process ID (PID) of the last background command ($!)
MLFLOW_PID=$!
echo "MLflow server started with PID: $MLFLOW_PID"
# Wait a moment to ensure the server starts
sleep 5
# Set the tracking URI for any Python scripts run within this bash script
export MLFLOW_TRACKING_URI="http://127.0.0.1:${MLFLOW_PORT}"
echo "Running the main ML job..."
nvidia-smi
source .venv-gptoss-sft/bin/activate
python src/fine_tuning/sft/gptoss-sft-cpsa.py "$@"
sleep 10
echo "Training job finished."
