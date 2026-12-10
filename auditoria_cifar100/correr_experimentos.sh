#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
auditDir=auditoria_cifar100
py="$auditDir/.venv/bin/python"
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8

milestoneList=$("$py" -c 'import json,sys; print(*json.load(open(sys.argv[1]))["shared"]["milestones"])' \
  "$auditDir/experimentos.json")
candidateList=$("$py" -c 'import json,sys; print(*json.load(open(sys.argv[1]))["candidates"])' \
  "$auditDir/experimentos.json")
read -r -a milestones <<< "$milestoneList"
read -r -a candidates <<< "$candidateList"

for epoch in "${milestones[@]}"; do
  printf -v label 'ep%03d' "$epoch"
  for candidate in "${candidates[@]}"; do
    if [[ -f "$auditDir/artefactos/metricas/entrenamiento/$candidate/$label.json" && \
          -f "$auditDir/artefactos/entrenamiento/$candidate/$label.espdl" && \
          -f "$auditDir/artefactos/entrenamiento/$candidate/$label.onnx" ]]; then
      continue
    fi
    "$py" -u "$auditDir/entrenamiento.py" "$candidate" entrenar --hasta "$epoch"
    "$py" -u "$auditDir/entrenamiento.py" "$candidate" validar
  done
done

for candidate in "${candidates[@]}"; do
  "$py" -u "$auditDir/entrenamiento.py" "$candidate" validar --mejor
done
