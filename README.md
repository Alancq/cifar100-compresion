# Compresión de CIFAR-100 para ESP32-S3

Se entrenaron clasificadores de imágenes para reducir el tamaño en flash, los MACs y el pico de activaciones de la ResNet-56 de referencia. Se utilizaron únicamente CIFAR-100 y los pesos provistos por la cátedra. La implementación y la documentación se desarrollaron con asistencia de IA.

## Arquitecturas y entrenamiento

Primero se compararon las arquitecturas con el evaluador rápido y se midió el tamaño del archivo ESP-DL. La ResNet-20 se descartó porque requería 40,82 millones de MACs y 48 KiB de activaciones. Se entrenaron tres variantes con reducción temprana de la resolución. La residual reducida quedó como respaldo. Para Plata se usaron bloques residuales invertidos y para Oro, convoluciones separables en profundidad. [Mediciones por arquitectura](auditoria_cifar100/evidencias/)

Cada candidato se entrenó durante 120 épocas en una RTX 3070, con semilla 0, lotes de 128 y precisión mixta FP16. Se utilizó SGD con Nesterov, regularización de pesos de 0,0005 y OneCycleLR con tasa máxima de 0,1 y momentum cíclico entre 0,85 y 0,95. Para Plata y la residual se combinaron entropía cruzada y destilación desde la ResNet-56, con temperatura 4 y pesos de destilación de 0,5 y 0,9, respectivamente. Oro usó entropía cruzada. [Configuración](auditoria_cifar100/experimentos.json)

El split oficial, con semilla 2026, destinó 45.000 imágenes a entrenamiento y 5.000 a validación FP32 por época. Para comparar los checkpoints cuantizados se calibró INT8 con 512 imágenes de validación y se midió la precisión en las otras 4.488. Se seleccionaron Plata en la época 120 (64,64 % INT8) y Oro en la 116 (55,37 % INT8) antes de evaluar en test. [Manifiesto de selección](auditoria_cifar100/evidencias/entrenamiento/seleccion.json)

## Resultados oficiales en test

El evaluador docente cuantizó los dos ONNX con esp-ppq en CPU y midió la precisión top-1 sobre las 10.000 imágenes de test. El tamaño corresponde al archivo ESP-DL y el pico de activaciones es la estimación del evaluador. La fila de referencia proviene de `reglas.json`. [Salidas oficiales](auditoria_cifar100/evidencias/evaluacion_oficial/)

| Modelo | ESP-DL | MACs | Pico de activaciones | FP32 | INT8 simulada | Score | Nivel |
|---|---:|---:|---:|---:|---:|---:|---|
| ResNet-56 | 949,0 KiB | 125,75 M | 48 KiB | 72,06 % | 71,83 % | 1,0000 | Ninguno |
| [Plata](auditoria_cifar100/modelos_finales/plata.onnx) | 113,4 KiB | 4,69 M | 18 KiB | 63,24 % | 62,74 % | 0,0784 | Plata |
| [Oro](auditoria_cifar100/modelos_finales/oro.onnx) | 53,0 KiB | 1,15 M | 14 KiB | 56,18 % | 54,18 % | 0,0325 | Oro |

![Precisión INT8 frente al score, con fronteras de Pareto separadas para validación y test](auditoria_cifar100/graficos/pareto.png)

## Reproducción

**Evaluación de los ONNX entregados.** Desde la raíz, en Linux con Bash, `uv`, `curl`, `tar` y `flock`, se prepara el entorno aislado. La primera ejecución requiere Internet. El evaluador utiliza los ONNX incluidos y se ejecuta en CPU.

```bash
bash auditoria_cifar100/preparar.sh
bash auditoria_cifar100/evaluar_final.sh
```

Se comprueban los hashes de los modelos y del caché. Los nuevos JSON se comparan byte por byte con las referencias oficiales y los ESP-DL, por SHA-256. Cada ejecución guarda sus salidas en una carpeta nueva bajo `auditoria_cifar100/artefactos/evaluaciones/`.

**Entrenamiento desde cero.** En una copia limpia, después de ejecutar `preparar.sh`, el lanzador entrena los tres candidatos en una GPU CUDA y exporta los ONNX durante la validación. En una ejecución posterior se reanuda desde el último checkpoint disponible. Los comandos `cmp` permiten comprobar si las exportaciones coinciden exactamente con las entregadas. Una corrida con otra GPU o con versiones distintas de las bibliotecas puede producir pesos diferentes.

```bash
bash auditoria_cifar100/correr_experimentos.sh
dir=auditoria_cifar100
cmp "$dir/artefactos/entrenamiento/plata_ir/ep120.onnx" "$dir/modelos_finales/plata.onnx"
cmp "$dir/artefactos/entrenamiento/oro_dws/ep116.onnx" "$dir/modelos_finales/oro.onnx"
```

## Conclusión

Plata alcanzó el umbral INT8 con un margen de 0,74 puntos porcentuales. Oro alcanzó el suyo con 2,18 puntos y requirió aproximadamente la cuarta parte de los MACs de Plata. Las mediciones corresponden al simulador oficial.

La preparación recupera el evaluador, las reglas, el baseline y las dependencias del commit docente `1da557579ee9ed7265af9df9158f82e68ee17e5c`. [Trabajo práctico original de FIUBA](https://github.com/FIUBA-Posgrado-Inteligencia-Artificial/IA_Embebida/tree/1da557579ee9ed7265af9df9158f82e68ee17e5c/evaluaciones/tp_cifar100)
