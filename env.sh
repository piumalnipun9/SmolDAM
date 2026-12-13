# source env.sh  (from the repo root on elgin)
export SMOLDAM_DATA=/mnt/ravindu/rvk_HDD/SmolDAM
export HF_HOME=$SMOLDAM_DATA/hf_cache
export PIP_CACHE_DIR=$SMOLDAM_DATA/pip_cache
export TMPDIR=$SMOLDAM_DATA/tmp
export PYTHONPATH=$(pwd):$PYTHONPATH
export PY=$SMOLDAM_DATA/venv/bin/python
# GPU 1 is faulty: use 2 (default) or 0
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2}
# compile / kernel caches also default to $HOME (elgin's full root disk): keep them on the HDD
export XDG_CACHE_HOME=$SMOLDAM_DATA/cache
export VLLM_CACHE_ROOT=$SMOLDAM_DATA/cache/vllm
export TRITON_CACHE_DIR=$SMOLDAM_DATA/cache/triton
export TORCHINDUCTOR_CACHE_DIR=$SMOLDAM_DATA/cache/inductor
export TORCH_EXTENSIONS_DIR=$SMOLDAM_DATA/cache/torch_extensions
# flashinfer JIT cache defaults to ~/.cache (root disk, full); vLLM usage stats also write under ~
export FLASHINFER_WORKSPACE_BASE=$SMOLDAM_DATA/cache
export VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1
