#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
auditDir=auditoria_cifar100
officialDir=evaluaciones/tp_cifar100
artifactDir="$auditDir/artefactos"
ppqCommit=41687222823d42e43d0dadd67011c75d361b0c2c
ppqArchive="$artifactDir/esp-ppq-4168722.tar.gz"
trainArchive="$artifactDir/cifar100_train.parquet"
ppqSource="$auditDir/.tools/esp-ppq"
requirements="$auditDir/.tools/requirements-oficial.txt"
pythonBin="$auditDir/.venv/bin/python"

export UV_PYTHON_INSTALL_DIR="$PWD/$auditDir/.python"
export UV_CACHE_DIR="$PWD/$auditDir/.uv-cache"
mkdir -p "$artifactDir" "$officialDir" "$ppqSource"
officialCommit=1da557579ee9ed7265af9df9158f82e68ee17e5c
sourceUrl="https://raw.githubusercontent.com/FIUBA-Posgrado-Inteligencia-Artificial/IA_Embebida"
while read -r expectedHash filePath; do
  if [[ ! -f "$filePath" ]]; then
    tempFile=$(mktemp "$officialDir/.descarga.XXXXXXXX")
    curl --fail --location --retry 2 --silent --show-error "$sourceUrl/$officialCommit/$filePath" -o "$tempFile"
    printf '%s  %s\n' "$expectedHash" "$tempFile" | sha256sum -c -
    mv "$tempFile" "$filePath"
  fi
done < "$auditDir/evidencias/originales.sha256"

if [[ ! -f "$ppqArchive" ]]; then
  curl --fail --location --retry 2 --silent --show-error \
    "https://codeload.github.com/espressif/esp-ppq/tar.gz/$ppqCommit" -o "$ppqArchive.part"
  mv "$ppqArchive.part" "$ppqArchive"
fi
if [[ ! -f "$trainArchive" ]]; then
  curl --fail --location --retry 2 --silent --show-error \
    'https://huggingface.co/api/datasets/uoft-cs/cifar100/parquet/cifar100/train/0.parquet' \
    -o "$trainArchive.part"
  mv "$trainArchive.part" "$trainArchive"
fi
sha256sum -c "$auditDir/evidencias/originales.sha256" \
  "$auditDir/evidencias/esp-ppq-fuente.sha256" "$auditDir/evidencias/cifar100.sha256"

uv python install 3.11.16 --no-bin
uv venv --python 3.11.16 --allow-existing "$auditDir/.venv"
uv export --project "$officialDir" --format requirements.txt --frozen --no-annotate \
  --no-header --no-emit-package esp-ppq > "$requirements"
uv pip sync --python "$pythonBin" --require-hashes "$requirements"
# El lock oficial aplica un override a ONNX
tar -xzf "$ppqArchive" -C "$ppqSource" --strip-components=1
uv pip install --python "$pythonBin" --no-deps "$ppqSource"
