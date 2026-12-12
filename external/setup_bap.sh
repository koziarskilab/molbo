#!/bin/bash
set -e

repo=git@github.com:koziarskilab/BindingAffinityPipeline.git
commit=ca3e543e319ee23f98580f6916401ff7db39c7cf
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
