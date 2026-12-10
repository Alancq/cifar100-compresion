# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib==3.11.1"]
# ///

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, PercentFormatter


projectDir = Path(__file__).resolve().parent
evidenceDir = projectDir / "evidencias"
trainingDir = evidenceDir / "entrenamiento"
outputDir = projectDir / "graficos"
rulesPath = projectDir.parent / "evaluaciones" / "tp_cifar100" / "reglas.json"
names = {"baseline": "ResNet-56", "bronce_residual": "Bronce residual",
         "plata_ir": "Plata IR", "oro_dws": "Oro DWS"}
colors = {"baseline": "#59677C", "bronce_residual": "#72529A",
          "plata_ir": "#12648D", "oro_dws": "#A45C00"}
candidateOrder = ("bronce_residual", "plata_ir", "oro_dws")
testOrder = ("baseline", "plata_ir", "oro_dws")


def readJson(path):
    return json.loads(path.read_text(encoding="utf-8"))


def number(value, decimals):
    return f"{value:.{decimals}f}".replace(".", ",")


def saveFigure(fig, fileName):
    fig.savefig(outputDir / fileName, dpi=170, facecolor="white")
    plt.close(fig)


def paretoLine(axis, points):
    frontier = []
    for score, accuracy in sorted(points, key=lambda point: (point[0], -point[1])):
        if not frontier or accuracy > frontier[-1][1]:
            frontier.append((score, accuracy))
    axis.plot(*zip(*frontier), color="#59677C", linewidth=1.45, linestyle="--", zorder=1)


def paretoFigure(results, reviews, rules):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.6, 4.4))
    fig.suptitle("Precisión INT8 frente al score", x=0.065, ha="left")
    validationPoints = []
    for candidate in candidateOrder:
        points = [(0.5 * (row["pesos_bytes"] / rules["base_bytes"] + row["macs"] / rules["base_macs"]),
                   100 * row["valInt8"]) for row in reviews[candidate]]
        validationPoints.extend(points)
        left.scatter(*zip(*points), color=colors[candidate], s=39, label=names[candidate], zorder=3)
    paretoLine(left, validationPoints)
    left.set_title("Validación · 4.488 imágenes por checkpoint", loc="left")
    left.set(xlim=(0.022, 0.135), ylim=(32, 69))
    left.legend(loc="lower right", fontsize=8.5, frameon=False)

    testPoints = []
    for name in testOrder:
        score, accuracy = results[name]["score"], 100 * results[name]["acc_int8"]
        testPoints.append((score, accuracy))
        right.scatter(score, accuracy, color=colors[name], s=54, zorder=3)
        offset = (6, 8) if name == "baseline" else (6, -13)
        right.annotate(names[name], (score, accuracy), xytext=offset, textcoords="offset points", fontsize=9)
    paretoLine(right, testPoints)
    right.set_title("Test oficial · 10.000 imágenes por modelo", loc="left")
    right.set(xscale="log", xlim=(0.025, 2.0), ylim=(49, 76))
    right.xaxis.set_major_locator(FixedLocator([0.03, 0.05, 0.1, 0.2, 0.5, 1]))
    right.minorticks_off()
    for axis in (left, right):
        axis.set(xlabel="Score (menor es mejor)", ylabel="Precisión top-1 INT8")
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: number(value, 2)))
        axis.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        axis.grid()
    right.set_xlabel("Score (escala logarítmica)")
    fig.text(0.065, 0.02, "La línea discontinua une los puntos no dominados de cada partición.",
             fontsize=9, color="#526277")
    fig.tight_layout(rect=(0, 0.065, 1, 0.97), w_pad=2.7)
    saveFigure(fig, "pareto.png")


def main():
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
                         "figure.titlesize": 15, "figure.titleweight": "bold", "grid.color": "#DEE5ED"})
    rules = readJson(rulesPath)
    results = {"baseline": {**rules["base"], "score": 1.0},
               "plata_ir": readJson(evidenceDir / "evaluacion_oficial" / "plata.json"),
               "oro_dws": readJson(evidenceDir / "evaluacion_oficial" / "oro.json")}
    reviews = {name: [readJson(path) for path in sorted((trainingDir / name).glob("ep*.json"))]
               for name in candidateOrder}
    outputDir.mkdir(exist_ok=True)
    paretoFigure(results, reviews, rules)


if __name__ == "__main__":
    main()
