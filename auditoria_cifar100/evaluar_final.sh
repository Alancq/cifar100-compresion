#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
projectDir=auditoria_cifar100
officialDir=evaluaciones/tp_cifar100
referenceDir="$projectDir/evidencias/evaluacion_oficial"
artifactDir="$projectDir/artefactos"
cacheDir="$officialDir/datasets"
pythonBin="$projectDir/.venv/bin/python"
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4
TIMEFORMAT='Tiempo real: %3R s'

mkdir -p "$artifactDir/evaluaciones" "$cacheDir"
runDir=$(mktemp -d "$artifactDir/evaluaciones/corrida.XXXXXXXX")
mkdir "$runDir/espdl"
printf 'Resultados de esta ejecución en %s\n' "$runDir"
exec > >(tee "$runDir/ejecucion.log") 2>&1

sha256sum -c "$projectDir/evidencias/originales.sha256" "$referenceDir/onnx_antes_test.sha256"
grep -F "  $projectDir/evidencias/entrenamiento/seleccion.json" "$referenceDir/integridad.txt" | sha256sum -c -

# Los dos Parquet se verifican antes de construir el NPZ con datos.py
(
  flock -x 9
  tempDir=$(mktemp -d "$cacheDir/.preparacion.XXXXXXXX")
  trap 'rm -rf -- "$tempDir"' EXIT
  for split in train test; do
    fileName="cifar100_${split}.parquet"
    filePath="$cacheDir/$fileName"
    expectedHash=$(awk -v path="$filePath" '$2 == path {print $1}' "$referenceDir/cifar100_evaluacion.sha256")
    if [[ ! -f "$filePath" ]]; then
      if [[ "$split" == train && -f "$artifactDir/$fileName" ]]; then
        cp "$artifactDir/$fileName" "$tempDir/$fileName"
      else
        curl --fail --location --retry 2 --silent --show-error \
          "https://huggingface.co/api/datasets/uoft-cs/cifar100/parquet/cifar100/$split/0.parquet" \
          -o "$tempDir/$fileName"
      fi
      printf '%s  %s\n' "$expectedHash" "$tempDir/$fileName" | sha256sum -c -
      mv "$tempDir/$fileName" "$filePath"
    fi
    printf '%s  %s\n' "$expectedHash" "$filePath" | sha256sum -c -
    ln "$filePath" "$tempDir/$fileName"
  done
  if [[ ! -f "$cacheDir/cifar100.npz" ]]; then
    PYTHONPATH="$officialDir" "$pythonBin" -c \
      'import sys, datos; from pathlib import Path; datos._descargar_npz(Path(sys.argv[1]))' "$tempDir"
    expectedHash=$(awk -v path="$cacheDir/cifar100.npz" '$2 == path {print $1}' "$referenceDir/cifar100_evaluacion.sha256")
    printf '%s  %s\n' "$expectedHash" "$tempDir/cifar100.npz" | sha256sum -c -
    mv "$tempDir/cifar100.npz" "$cacheDir/cifar100.npz"
  fi
  sha256sum -c "$referenceDir/cifar100_evaluacion.sha256"
) 9>"$cacheDir/.preparacion.lock"

for modelName in plata oro; do
  commandArgs=("$pythonBin" -u "$officialDir/evaluar.py" "$projectDir/modelos_finales/$modelName.onnx"
    --device cpu --n-test 10000 --verbose
    --espdl "$runDir/espdl/$modelName.espdl" --json "$runDir/$modelName.json")
  printf '%q ' "${commandArgs[@]}"
  printf '\n'
  { time "${commandArgs[@]}"; } 2>&1 | tee "$runDir/$modelName.log"
  grep -Fq 'accuracy en 10000 imágenes de test' "$runDir/$modelName.log"
  cmp "$referenceDir/$modelName.json" "$runDir/$modelName.json"
  expectedHash=$(awk -v path="$artifactDir/evaluacion_oficial/$modelName.espdl" '$2 == path {print $1}' "$referenceDir/espdl.sha256")
  printf '%s  %s\n' "$expectedHash" "$runDir/espdl/$modelName.espdl" | sha256sum -c -
done
printf 'Los dos JSON y los dos ESP-DL coinciden con las referencias oficiales\n'
