#!/usr/bin/env bash
# Create the independent A′ model registration used for the Ouro benchmarks.
set -euo pipefail

destination=${1:?usage: prepare-reference.sh DIRECTORY}
source_dir=$(cd "$(dirname "$0")" && pwd)
revision=a82f1b388fe625038502eaa593690ed055fc4dd1

mkdir -p "$destination"
staging=$(mktemp -d "$destination/.restore.XXXXXX")
trap 'rm -rf -- "$staging"' EXIT
curl --fail --silent --show-error --location --connect-timeout 10 --max-time 30 \
  "https://raw.githubusercontent.com/vllm-project/vllm/$revision/vllm/model_executor/models/ouro.py" \
  -o "$staging/upstream_ouro.py"
patch -s "$staging/upstream_ouro.py" "$source_dir/restore-api.diff"
cat > "$staging/ouro_reference.py" <<'PY'
def register():
    from vllm.model_executor.models import ModelRegistry

    ModelRegistry.register_model("OuroForCausalLM", "upstream_ouro:OuroForCausalLM")
PY
metadata="$staging/ouro_reference-1.0.dist-info"
mkdir "$metadata"
printf 'Metadata-Version: 2.1\nName: ouro-reference\nVersion: 1.0\n' > "$metadata/METADATA"
printf '[vllm.general_plugins]\nouro_reference = ouro_reference:register\n' > "$metadata/entry_points.txt"
mkdir -p "$destination/ouro_reference-1.0.dist-info"
mv "$metadata/METADATA" "$metadata/entry_points.txt" "$destination/ouro_reference-1.0.dist-info/"
mv "$staging/upstream_ouro.py" "$staging/ouro_reference.py" "$destination/"
