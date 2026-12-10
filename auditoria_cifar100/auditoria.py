import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
from time import perf_counter

import numpy as np
import onnx
import torch
import torch.nn.functional as F

auditDir = Path(__file__).resolve().parent
officialDir = auditDir.parent / "evaluaciones" / "tp_cifar100"
artifactDir = auditDir / "artefactos"
evidenceDir = artifactDir / "metricas"
baseline = officialDir / "baseline_resnet56"
sys.path.insert(0, str(officialDir))

import datos
import entrenar
import evaluar
import modelos

configs = json.loads((auditDir / "candidatos.json").read_text())
seed = 0


def writeResult(name, result):
    content = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    (evidenceDir / f"{name}.json").write_text(content + "\n")
    print(content, flush=True)


def loadTrainingData():
    cache = artifactDir / "cifar100.npz"
    if not cache.exists():
        from PIL import Image
        import pyarrow.parquet as parquet

        source = artifactDir / "cifar100_train.parquet"
        table = parquet.read_table(source).to_pydict()
        imageColumn = "img" if "img" in table else "image"
        images = np.stack([
            np.asarray(Image.open(io.BytesIO(row["bytes"])).convert("RGB"))
            for row in table[imageColumn]
        ])
        labels = np.asarray(table["fine_label"], dtype=np.int64)
        temporary = cache.with_suffix(".tmp")
        with temporary.open("wb") as output:
            np.savez(output, x_train=images, y_train=labels)
        temporary.replace(cache)

    x, y = datos._cargar(True, root=artifactDir)
    assert x.shape == (50_000, 3, 32, 32) and x.dtype == torch.uint8
    assert torch.equal(y.bincount(), torch.full((100,), 500, dtype=torch.long))
    # Misma permutación y mismo orden que cargar_splits de datos.py
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(datos.SEMILLA_SPLIT))
    valIndices = order[:datos.N_VAL]
    trainIndices = order[datos.N_VAL:]
    return x, y, trainIndices, valIndices


def checkData():
    _, y, trainIndices, valIndices = loadTrainingData()
    result = {"splitSeed": datos.SEMILLA_SPLIT}
    for name, indices in (("train", trainIndices), ("val", valIndices)):
        result[name] = {
            "count": len(indices), "classes": int(y[indices].unique().numel()),
            "indexSha256": hashlib.sha256(indices.numpy().tobytes()).hexdigest(),
        }
    overlap = np.intersect1d(trainIndices.numpy(), valIndices.numpy()).size
    assert overlap == 0
    with np.load(artifactDir / "cifar100.npz") as cache:
        result["arrays"] = cache.files
    result["overlap"] = overlap
    writeResult("split", result)


def loadTeacher(device):
    checkpoint = torch.load(baseline.with_suffix(".pth"), map_location="cpu", weights_only=True)
    teacher = modelos.construir(checkpoint["cfg"])
    teacher.load_state_dict(checkpoint["state_dict"], strict=True)
    return teacher.to(device).eval()


@torch.no_grad()
def checkBaseline():
    import onnxruntime as ort

    teacher = loadTeacher("cpu")
    onnxPath = baseline.with_suffix(".onnx")
    onnx.checker.check_model(str(onnxPath), full_check=True)
    session = ort.InferenceSession(str(onnxPath), providers=["CPUExecutionProvider"])
    x = torch.randn(1, 3, 32, 32)
    torchOutput = teacher(x).numpy()
    onnxOutput = session.run(None, {session.get_inputs()[0].name: x.numpy()})[0]
    np.testing.assert_allclose(torchOutput, onnxOutput, rtol=1e-4, atol=1e-4)
    writeResult("baseline_archivos", {
        "pthBytes": baseline.with_suffix(".pth").stat().st_size,
        "onnxBytes": onnxPath.stat().st_size,
        "shape": list(onnxOutput.shape),
        "maxAbsoluteError": float(np.max(np.abs(torchOutput - onnxOutput))),
    })


def checkCuda():
    import importlib.metadata as metadata
    import platform

    assert torch.cuda.is_available(), "CUDA no está disponible"
    device = torch.cuda.get_device_properties(0)
    layer = torch.nn.Conv2d(3, 16, 3).cuda()
    x = torch.randn((8, 3, 32, 32), device="cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        output = layer(x)
        loss = output.float().square().mean()
    loss.backward()
    torch.cuda.synchronize()
    assert torch.isfinite(layer.weight.grad).all()
    writeResult("cuda", {
        "python": platform.python_version(), "pytorch": torch.__version__,
        "cudaRuntime": torch.version.cuda, "cuDNN": torch.backends.cudnn.version(),
        "gpu": device.name, "computeCapability": [device.major, device.minor],
        "vramBytes": device.total_memory, "convolutionDtype": str(output.dtype),
        "finiteGradient": True,
        "packages": {name: metadata.version(name) for name in (
            "torchvision", "onnx", "onnxruntime", "onnxsim", "esp-ppq", "numpy",
        )},
    })


def exportCandidates(names):
    allConfigs = {"resnet20_control": modelos.CONFIGS["resnet20"], **configs}
    for name in names or allConfigs:
        torch.manual_seed(seed)
        onnxPath = artifactDir / f"{name}.onnx"
        modelos.exportar_onnx(modelos.construir(allConfigs[name]), onnxPath)
        onnx.checker.check_model(str(onnxPath), full_check=True)
        print(onnxPath.name, flush=True)


def quantizeModel(onnxPath, validate, outputDir=artifactDir):
    import onnxruntime as ort
    from esp_ppq.executor import TorchExecutor
    from esp_ppq.parser.espdl.FlatBuffers.Dl.Model import Model

    model = onnx.load(str(onnxPath))
    errors = evaluar.verificar_interfaz(model)
    model = evaluar.simplificar(model)
    if errors or evaluar.ops_no_permitidos(model):
        raise ValueError((errors, evaluar.ops_no_permitidos(model)))

    x, y, _, valIndices = loadTrainingData()
    calib = datos.normalizar(x[valIndices[:evaluar.N_CALIB]]).split(32)
    simplified = outputDir / f"{onnxPath.stem}.simpl.onnx"
    espdlPath = outputDir / f"{onnxPath.stem}.espdl"
    onnx.save(model, str(simplified))
    start = perf_counter()
    with evaluar.silencio():
        graph = evaluar.cuantizar(simplified, espdlPath, list(calib), "cpu")
    elapsed = perf_counter() - start
    payload = espdlPath.read_bytes()
    magic, encrypted, size = struct.unpack_from("<4sII4x", payload)
    assert magic == b"EDL2" and encrypted == 0 and size == len(payload) - 16
    exportedGraph = Model.GetRootAs(payload, 16).Graph()
    assert exportedGraph.InputLength() == exportedGraph.OutputLength() == 1
    assert exportedGraph.NodeLength() > 0
    exportedOps = {
        exportedGraph.Node(i).OpType().decode() for i in range(exportedGraph.NodeLength())
    }

    indices = valIndices[evaluar.N_CALIB:]
    probe = datos.normalizar(x[indices[:1]])
    with torch.no_grad():
        logits = TorchExecutor(graph=graph, device="cpu").forward(inputs=probe)[0]
    assert tuple(logits.shape) == (1, 100) and torch.isfinite(logits).all()
    session = ort.InferenceSession(str(simplified), providers=["CPUExecutionProvider"])
    floatLogits = session.run(None, {session.get_inputs()[0].name: probe.numpy()})[0]
    assert floatLogits.shape == (1, 100) and np.isfinite(floatLogits).all()

    result = {
        "pesos_bytes": len(payload),
        "calibrationImages": evaluar.N_CALIB,
        "calibrationSeconds": elapsed,
        "opsOnnx": sorted({node.op_type for node in model.graph.node}),
        "platformsPpq": dict(Counter(op.platform.name for op in graph.operations.values())),
        "container": magic.decode(),
        "nodesEspdl": exportedGraph.NodeLength(),
        "opsEspdl": sorted(exportedOps),
        "finiteLogits": True,
    }
    if validate:
        valData = datos.normalizar(x[indices])
        with torch.no_grad():
            result["valInt8"] = evaluar.accuracy_ppq(graph, valData, y[indices], "cpu")
        result["valFloat"] = evaluar.accuracy_float(simplified, valData, y[indices])
        result["validationImages"] = len(indices)
    return result


def timeEpoch(name, useTeacher):
    assert torch.cuda.is_available(), "La prueba de entrenamiento requiere CUDA"
    torch.backends.cudnn.benchmark = False
    torch.cuda.reset_peak_memory_stats()
    x, y, trainIndices, valIndices = loadTrainingData()
    trainX = datos.normalizar(x[trainIndices].cuda())
    trainY = y[trainIndices].cuda()
    valX = datos.normalizar(x[valIndices].cuda())
    valY = y[valIndices].cuda()

    config = configs[name]
    model = modelos.construir(config).cuda().to(memory_format=torch.channels_last)
    teacher = loadTeacher("cuda").to(memory_format=torch.channels_last) if useTeacher else None
    batchSize = 128
    totalSteps = (len(trainY) + batchSize - 1) // batchSize
    lr, weightDecay, alpha, temperature = 0.1, 5e-4, 0.9, 4.0
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True,
                                weight_decay=weightDecay)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=totalSteps,
                                                   pct_start=0.05, anneal_strategy="cos",
                                                   div_factor=10, final_div_factor=1000)
    scaler = torch.amp.GradScaler("cuda")
    losses = []
    torch.cuda.synchronize()
    start = perf_counter()
    for xBatch, yBatch in datos.batches(trainX, trainY, batchSize, shuffle=True):
        xBatch = datos.augment(xBatch).contiguous(memory_format=torch.channels_last)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(xBatch)
            loss = F.cross_entropy(logits, yBatch)
            if teacher is not None:
                with torch.no_grad():
                    targets = teacher(xBatch)
                softLoss = F.kl_div(F.log_softmax(logits.float() / temperature, dim=1),
                                    F.softmax(targets.float() / temperature, dim=1),
                                    reduction="batchmean") * temperature ** 2
                loss = alpha * softLoss + (1 - alpha) * loss
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
        losses.append(loss.detach())
    torch.cuda.synchronize()
    trainSeconds = perf_counter() - start
    start = perf_counter()
    valAccuracy = entrenar.evaluar(model, valX, valY)
    torch.cuda.synchronize()
    valSeconds = perf_counter() - start
    losses = torch.stack(losses).cpu()
    assert torch.isfinite(losses).all()
    resultName = f"{name}-{'kd' if useTeacher else 'ce'}-1ep"
    writeResult(resultName, {
        "candidate": name, "teacher": baseline.name if useTeacher else None,
        "epochs": 1, "seed": seed, "batchSize": batchSize, "steps": totalSteps,
        "lr": lr, "weightDecay": weightDecay, "alpha": alpha if useTeacher else None,
        "temperature": temperature if useTeacher else None,
        "trainSeconds": trainSeconds, "valSeconds": valSeconds, "valAccuracy": valAccuracy,
        "lossMean": losses.mean().item(), "lossFirst": losses[0].item(),
        "lossLast": losses[-1].item(),
        "vramPeakAllocatedMiB": torch.cuda.max_memory_allocated() / 2**20,
        "vramPeakReservedMiB": torch.cuda.max_memory_reserved() / 2**20,
        "ampScaleFinal": scaler.get_scale(),
    })
    model = model.float().to(memory_format=torch.contiguous_format)
    modelos.exportar_onnx(model, artifactDir / f"{resultName}.onnx")


def main():
    parser = argparse.ArgumentParser(description="Pruebas breves de CIFAR-100")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("datos", "baseline", "cuda"):
        commands.add_parser(command)
    export = commands.add_parser("exportar")
    export.add_argument("models", nargs="*")
    quantize = commands.add_parser("cuantizar")
    quantize.add_argument("model", type=Path)
    quantize.add_argument("--validar", action="store_true")
    train = commands.add_parser("entrenar")
    train.add_argument("model", choices=configs)
    train.add_argument("--teacher", action="store_true")
    args = parser.parse_args()
    for folder in (artifactDir, evidenceDir):
        folder.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    torch.set_num_threads(4)

    if args.command == "cuantizar":
        writeResult(f"{args.model.stem}.espdl", quantizeModel(args.model, args.validar))
    elif args.command == "entrenar":
        timeEpoch(args.model, args.teacher)
    elif args.command == "exportar":
        exportCandidates(args.models)
    else:
        commandsByName = {"datos": checkData, "baseline": checkBaseline, "cuda": checkCuda}
        commandsByName[args.command]()


if __name__ == "__main__":
    main()
