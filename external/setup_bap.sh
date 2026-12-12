#!/bin/bash
set -e

repo=git@github.com:koziarskilab/BindingAffinityPipeline.git
commit=25d0cccf8033e510629362ee3c409e0dabb31ec7
bap=external/binding_affinity_pipeline

if [ ! -e "$bap" ]; then
    git clone --no-checkout "$repo" "$bap"
    git -C "$bap" checkout --detach "$commit"
elif [ ! -e "$bap/.git" ] || [ "$(git -C "$bap" rev-parse HEAD)" != "$commit" ]; then
    echo "Expected BAP at $commit in $bap. Check the existing directory." >&2
    exit 1
fi

source .venv/bin/activate
uv pip install -e '.[hydra]' -e "$bap" 'setuptools>=80,<81'
deactivate

bash "$bap/external/setup_boltz.sh"
bash "$bap/external/setup_nesso.sh"
bash "$bap/external/setup_flashbind_flashbind.sh"
bash "$bap/external/setup_flashbind_fabind.sh"

# Cache the weights used by FlashBind and FABind+ before the first screen.
"$bap/external/envs/flashbind/.venv/bin/hf" download EvolutionaryScale/esm3-sm-open-v1
"$bap/external/envs/fabind/.venv/bin/python" -c 'import esm; esm.pretrained.esm2_t33_650M_UR50D()'
