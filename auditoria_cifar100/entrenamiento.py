import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from auditoria import (artifactDir, auditDir, baseline, configs, datos, evaluar, evidenceDir,
                       loadTeacher, loadTrainingData, modelos, officialDir, quantizeModel)

experiments = json.loads((auditDir / "experimentos.json").read_text())


def saveJson(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def saveCheckpoint(path, value):
    temporary = path.with_suffix(".pth.tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def captureRandomStates():
    numpyState = np.random.get_state()
    return {
        "python": random.getstate(), "numpy": [numpyState[0], numpyState[1].tolist(), *numpyState[2:]],
        "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
    }


def restoreRandomStates(states):
    random.setstate(states["python"])
    name, keys, position, hasGaussian, cachedGaussian = states["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, hasGaussian, cachedGaussian))
    torch.set_rng_state(states["torch"])
    torch.cuda.set_rng_state_all(states["cuda"])


def getRunConfig(name, epochs):
    shared = experiments["shared"]
    config = {**shared, **experiments["candidates"][name], "epochs": shared["epochs"] if epochs is None else epochs,
              "candidate": name, "architecture": configs[name], "splitSeed": datos.SEMILLA_SPLIT,
              "torch": str(torch.__version__), "cuda": torch.version.cuda,
              "gpu": torch.cuda.get_device_name(), "amp": "float16", "deterministic": True,
              "validation": "fp32", "teacherSha256": None}
    if config["alpha"] is not None:
        config["teacherSha256"] = hashlib.sha256(baseline.with_suffix(".pth").read_bytes()).hexdigest()
    return config


def trainEpoch(model, teacher, optimizer, scheduler, scaler, trainX, trainY, trainRows, config):
    model.train()
    losses, seenRows = [], []
    torch.cuda.synchronize()
    start = perf_counter()
    for xBatch, rows in datos.batches(trainX, trainRows, config["batchSize"], shuffle=True):
        xBatch = datos.augment(xBatch).contiguous(memory_format=torch.channels_last)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(xBatch)
            loss = F.cross_entropy(logits, trainY[rows])
            if teacher is not None:
                with torch.no_grad():
                    targets = teacher(xBatch)
                temperature, alpha = config["temperature"], config["alpha"]
                softLoss = F.kl_div(F.log_softmax(logits.float() / temperature, dim=1),
                                    F.softmax(targets.float() / temperature, dim=1),
                                    reduction="batchmean") * temperature ** 2
                loss = alpha * softLoss + (1 - alpha) * loss
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        losses.append(loss.detach() * len(rows))
        seenRows.append(rows)

    visited = torch.cat(seenRows)
    if not torch.equal(visited.sort().values, trainRows):
        raise RuntimeError("El entrenamiento debe visitar exactamente una vez cada fila de train")
    lossValues = torch.stack(losses)
    if not torch.isfinite(lossValues).all():
        raise FloatingPointError("Se detectaron pérdidas no finitas")
    meanLoss = lossValues.sum().item() / len(visited)
    return {"trainSamples": len(visited), "trainBatches": len(seenRows),
            "lastTrainBatch": len(seenRows[-1]), "trainLoss": meanLoss,
            "trainSeconds": perf_counter() - start}


@torch.inference_mode()
def validateEpoch(model, valX, valY, valRows, batchSize):
    model.eval()
    correct = torch.zeros((), device=valX.device, dtype=torch.int64)
    seenRows = []
    torch.cuda.synchronize()
    start = perf_counter()
    for xBatch, rows in datos.batches(valX, valRows, batchSize, shuffle=False):
        logits = model(xBatch.contiguous(memory_format=torch.channels_last))
        correct += (logits.argmax(1) == valY[rows]).sum()
        seenRows.append(rows)
    visited = torch.cat(seenRows)
    if not torch.equal(visited, valRows):
        raise RuntimeError("La validación debe visitar todas las filas en orden")
    accuracy = correct.item() / len(visited)
    return {"valSamples": len(visited), "valBatches": len(seenRows), "valFp32": accuracy,
            "valSeconds": perf_counter() - start}


def train(name, runDir, metricsDir, epochs, until):
    if not torch.cuda.is_available():
        raise RuntimeError("Este entrenamiento requiere CUDA")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    config = getRunConfig(name, epochs)
    until = config["epochs"] if until is None else until
    if not 1 <= until <= config["epochs"]:
        raise ValueError("La época de parada debe estar dentro del ciclo configurado")
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.cuda.reset_peak_memory_stats()

    x, y, trainIndices, valIndices = loadTrainingData()
    config["splitSha256"] = hashlib.sha256(torch.cat((trainIndices, valIndices)).numpy().tobytes()).hexdigest()
    trainX = datos.normalizar(x[trainIndices].cuda())
    valX = datos.normalizar(x[valIndices].cuda())
    trainY, valY = y[trainIndices].cuda(), y[valIndices].cuda()
    trainRows = torch.arange(len(trainY), device="cuda")
    valRows = torch.arange(len(valY), device="cuda")

    model = modelos.construir(config["architecture"]).cuda().to(memory_format=torch.channels_last)
    teacher = None
    if config["alpha"] is not None:
        teacher = loadTeacher("cuda").to(memory_format=torch.channels_last).requires_grad_(False)
    optimizer = torch.optim.SGD(model.parameters(), lr=config["lr"], momentum=0.9, nesterov=True,
                                weight_decay=config["weightDecay"])
    steps = math.ceil(len(trainRows) / config["batchSize"])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=config["lr"], total_steps=config["epochs"] * steps, pct_start=0.05,
        anneal_strategy="cos", div_factor=10, final_div_factor=1000,
    )
    scaler = torch.amp.GradScaler("cuda")
    lastPath, bestPath = runDir / "ultimo.pth", runDir / "mejor.pth"
    history, best = [], None
    if lastPath.exists():
        checkpoint = torch.load(lastPath, map_location="cpu", weights_only=True)
        if checkpoint["config"] != config:
            raise ValueError("La configuración no coincide con el checkpoint")
        model.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        history, best = checkpoint["history"], checkpoint["best"]
        restoreRandomStates(checkpoint["rng"])
        saveCheckpoint(bestPath, best)
        print(f"[{name}] reanudación desde época {len(history)}", flush=True)

    for epoch in range(len(history) + 1, until + 1):
        trainMetrics = trainEpoch(model, teacher, optimizer, scheduler, scaler, trainX, trainY, trainRows, config)
        valMetrics = validateEpoch(model, valX, valY, valRows, config["valBatchSize"])
        if trainMetrics["trainBatches"] != steps or scheduler.last_epoch != epoch * steps:
            raise RuntimeError("Los pasos del entrenamiento no coinciden con el ciclo programado")
        entry = {"epoch": epoch, **trainMetrics, **valMetrics, "lrAfter": optimizer.param_groups[0]["lr"],
                 "ampScale": scaler.get_scale(),
                 "vramPeakAllocatedMiB": torch.cuda.max_memory_allocated() / 2**20,
                 "vramPeakReservedMiB": torch.cuda.max_memory_reserved() / 2**20}
        history.append(entry)
        newBest = best is None or entry["valFp32"] > best["valFp32"]
        if newBest:
            best = {"epoch": epoch, "valFp32": entry["valFp32"], "cfg": config["architecture"],
                    "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()}}
        saveCheckpoint(lastPath, {
            "epoch": epoch, "config": config, "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(), "rng": captureRandomStates(), "history": history, "best": best,
        })
        if newBest:
            saveCheckpoint(bestPath, best)
        saveJson(metricsDir / "historia.json", {"config": config, "bestEpoch": best["epoch"], "history": history})
        print(f"[{name}] época {epoch:3d}/{config['epochs']}  val FP32 {entry['valFp32']:.2%}  "
              f"train {entry['trainSeconds']:.2f}s ({entry['trainSamples']} muestras)  "
              f"val {entry['valSeconds']:.2f}s ({entry['valSamples']} muestras)", flush=True)
    if history:
        saveJson(metricsDir / "historia.json", {"config": config, "bestEpoch": best["epoch"], "history": history})


def review(name, runDir, metricsDir, useBest):
    last = torch.load(runDir / "ultimo.pth", map_location="cpu", weights_only=True)
    checkpoint = last["best"] if useBest else last
    epoch = checkpoint["epoch"]
    label = f"ep{epoch:03d}"
    resultPath = metricsDir / f"{label}.json"
    if resultPath.exists() and (runDir / f"{label}.onnx").exists() and (runDir / f"{label}.espdl").exists():
        print(resultPath.read_text(), end="", flush=True)
        return
    torch.manual_seed(last["config"]["seed"])
    model = modelos.construir(last["config"]["architecture"])
    model.load_state_dict(checkpoint["state_dict"])
    onnxPath = runDir / f"{label}.onnx"
    modelos.exportar_onnx(model, onnxPath)
    quickPath = runDir / f"{label}.rapido.json"
    subprocess.run([sys.executable, str(officialDir / "evaluar.py"), str(onnxPath), "--rapido",
                    "--json", str(quickPath)], check=True)
    quantized = quantizeModel(onnxPath, validate=True, outputDir=runDir)
    static = json.loads(quickPath.read_text())
    levels = evaluar.niveles_cumplidos({**static, **quantized, "acc_int8": quantized["valInt8"]})
    training = last["history"][epoch - 1]
    result = {"candidate": name, "epoch": epoch, "fullValFp32": training["valFp32"],
              **static, **quantized, "levelsOnValidation": levels}
    saveJson(resultPath, result)
    print(resultPath.read_text(), end="", flush=True)


def main():
    evaluar.fijar_hashseed()
    parser = argparse.ArgumentParser(description="Entrenamiento y validación reproducibles de CIFAR-100")
    parser.add_argument("candidate", choices=experiments["candidates"])
    parser.add_argument("--runs", type=Path, default=artifactDir / "entrenamiento")
    parser.add_argument("--metrics", type=Path, default=evidenceDir / "entrenamiento")
    commands = parser.add_subparsers(dest="command", required=True)
    trainCommand = commands.add_parser("entrenar")
    trainCommand.add_argument("--epocas", type=int)
    trainCommand.add_argument("--hasta", type=int)
    reviewCommand = commands.add_parser("validar")
    reviewCommand.add_argument("--mejor", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    runDir, metricsDir = args.runs / args.candidate, args.metrics / args.candidate
    for folder in (runDir, metricsDir):
        folder.mkdir(parents=True, exist_ok=True)
    with (runDir / ".lock").open("a") as runLock:
        try:
            fcntl.flock(runLock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Ya hay un proceso usando {runDir}")
        if args.command == "entrenar":
            train(args.candidate, runDir, metricsDir, args.epocas, args.hasta)
        else:
            review(args.candidate, runDir, metricsDir, args.mejor)


if __name__ == "__main__":
    main()
