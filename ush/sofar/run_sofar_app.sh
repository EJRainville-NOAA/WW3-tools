#!/bin/bash
#SBATCH --nodes=1
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -A marine-cpu
#SBATCH -J sofar_dash_app
#SBATCH -o run_sofar_app.out
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --open-mode=truncate

# ====== USER INPUT ================
CONFIG_FILE="/scratch3/NCEPDEV/marine/Edwin.Rainville/ww3-tools-app/ush/sofar/plot_sofar_evaluation_config.yaml"
WW3TOOLS_DIR="/scratch3/NCEPDEV/marine/Edwin.Rainville/ww3-tools-app"

APP_PORT=8050

# Environment selector: "conda" (recommended for Dash/Plotly) or "ursa"
ENV_TYPE="conda"
CONDA_ENV_PATH="/scratch3/NCEPDEV/marine/Edwin.Rainville/envs/sofar"
# ==================================

echo "Loading environment: ${ENV_TYPE}"
module purge

if [ "${ENV_TYPE}" = "conda" ]; then
    module load rdhpcs-conda
    eval "$(conda shell.bash hook)"
    conda activate "${CONDA_ENV_PATH}"
elif [ "${ENV_TYPE}" = "ursa" ]; then
    module use /scratch4/NCEPDEV/marine/Saeideh.Banihashemi/installs/python-modules/
    module load ursa-env
    module load bufr
    export PATH="/scratch4/NCEPDEV/marine/Saeideh.Banihashemi/installs/ursa-env/bin:$PATH"
else
    echo "Error: Unknown ENV_TYPE '${ENV_TYPE}'. Choose 'conda' or 'ursa'."
    exit 1
fi

export PYTHONPATH="${WW3TOOLS_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
APP_SCRIPT="${WW3TOOLS_DIR}/ww3tools/scripts/sofar_interactive_app.py"
NODE_HOST=$(hostname)

read -r TUNNEL_HOST TUNNEL_PORT TUNNEL_USER APP_PORT < <(python -c "
import sys, yaml
with open('${CONFIG_FILE}') as f:
    cfg = yaml.safe_load(f) or {}
t = cfg['tunnel']
a = cfg['app']
print(t['host'], t['port'], t['user'], a['port'])
")

echo "============================================================"
echo " SOFAR Interactive App on compute node: ${NODE_HOST}"
echo " Run in a local terminal (with ursa-tunnel active):"
echo "   ssh -N -p ${TUNNEL_PORT} -L ${APP_PORT}:${NODE_HOST}:${APP_PORT} ${TUNNEL_USER}@${TUNNEL_HOST}"
echo " Then open: http://127.0.0.1:${APP_PORT}"
echo ""
echo " When finished, cancel this job on Ursa:"
echo "   scancel ${SLURM_JOB_ID}"
echo "============================================================"

# Start the app (use -u so output flushes to the .out log immediately)
python -u "${APP_SCRIPT}" --config "${CONFIG_FILE}" --port "${APP_PORT}"

echo "App server stopped."