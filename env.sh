# source env.sh  (from the repo root on elgin)
export SMOLDAM_DATA=/mnt/ravindu/rvk_HDD/SmolDAM
export HF_HOME=$SMOLDAM_DATA/hf_cache
export PIP_CACHE_DIR=$SMOLDAM_DATA/pip_cache
export TMPDIR=$SMOLDAM_DATA/tmp
export PYTHONPATH=$(pwd):$PYTHONPATH
export PY=$SMOLDAM_DATA/venv/bin/python
# GPU 1 is faulty: use 2 (default) or 0
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2}
