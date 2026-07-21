import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve, f1_score,
    sensitivity_score, recall_score
)
import os, sys
sys.path.insert(0, os.path.dirname(__file__))

from dataset import obtener_dataloaders
from model   import ResNet1D

# ─── Configuración ──────────────────────────────────────────────────
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RUTA_MODELO = "models/mejor_modelo.pt"
UMBRAL      = 0.5   # umbral de clasificación (ajustable)


# ─── Cargar modelo entrenado ─────────────────────────────────────────
def cargar_modelo():
    modelo = ResNet1D().to(DEVICE)
    checkpoint = torch.load(RUTA_MODELO, map_location=DEVICE)
    modelo.load_state_dict(checkpoint["model_state_dict"])
    modelo.eval()
    print(f"Modelo cargado — epoch {checkpoint['epoch']}, "
          f"val_loss={checkpoint['val_loss']:.4f}")
    return modelo


# ─── Obtener predicciones sobre el conjunto de prueba ───────────────
def obtener_predicciones(modelo, test_loader):
    probs_lista  = []
    labels_lista = []

    with torch.no_grad():
        for señales, etiquetas in test_loader:
            señales = señales.to(DEVICE)
            salida  = modelo(señales)
            probs   = torch.sigmoid(salida).squeeze(1).cpu().numpy()
            probs_lista.append(probs)
            labels_lista.append(etiquetas.numpy())

    probs_all  = np.concatenate(probs_lista)
    labels_all = np.concatenate(labels_lista)
    return probs_all, labels_all


# ─── Calcular métricas clínicas ──────────────────────────────────────
def calcular_metricas(probs, labels, umbral=UMBRAL):
    preds = (probs >= umbral).astype(int)

    tn, fp, fn, tp = confusion_matrix(labels, preds).ravel()

    sensibilidad = tp / (tp + fn)   # recall / tasa detección IAM
    especificidad = tn / (tn + fp)  # tasa correctos no-IAM
    auc_roc      = roc_auc_score(labels, probs)
    f1           = f1_score(labels, preds)
    precision    = tp / (tp + fp) if (tp + fp) > 0 else 0

    print("\n" + "═"*50)
    print("     RESULTADOS DE EVALUACIÓN — CONJUNTO PRUEBA")
    print("═"*50)
    print(f"  AUC-ROC        : {auc_roc:.4f}  (objetivo: > 0.90)")
    print(f"  Sensibilidad   : {sensibilidad*100:.2f}%  (mínimo: 85%)")
    print(f"  Especificidad  : {especificidad*100:.2f}%  (mínimo: 80%)")
    print(f"  F1-Score       : {f1:.4f}")
    print(f"  Precisión      : {precision*100:.2f}%")
    print("─"*50)
    print(f"  Verdaderos Positivos (TP) : {tp}  — IAM detectado ✅")
    print(f"  Verdaderos Negativos (TN) : {tn}  — No-IAM correcto ✅")
    print(f"  Falsos Positivos (FP)     : {fp}  — Alarma falsa ⚠️")
    print(f"  Falsos Negativos (FN)     : {fn}  — IAM no detectado ❌")
    print("═"*50)

    # Verificar objetivos del anteproyecto
    print("\n  Verificación de objetivos:")
    print(f"  AUC-ROC > 0.90  : {'✅' if auc_roc > 0.90 else '❌'} ({auc_roc:.4f})")
    print(f"  Sensibilidad ≥ 85% : {'✅' if sensibilidad >= 0.85 else '❌'} ({sensibilidad*100:.2f}%)")
    print(f"  Especificidad ≥ 80% : {'✅' if especificidad >= 0.80 else '❌'} ({especificidad*100:.2f}%)")

    return {
        "auc_roc": auc_roc,
        "sensibilidad": sensibilidad,
        "especificidad": especificidad,
        "f1": f1,
        "precision": precision,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn
    }


# ─── Graficar resultados ─────────────────────────────────────────────
def graficar_resultados(probs, labels, metricas):
    os.makedirs("resultados", exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 1 — Curva ROC
    fpr, tpr, _ = roc_curve(labels, probs)
    axes[0].plot(fpr, tpr, color="royalblue", lw=2,
                 label=f"AUC = {metricas['auc_roc']:.4f}")
    axes[0].plot([0,1],[0,1], "k--", lw=1)
    axes[0].axhline(y=0.85, color="green", linestyle=":", label="Sens. objetivo 85%")
    axes[0].set_xlabel("Tasa Falsos Positivos")
    axes[0].set_ylabel("Tasa Verdaderos Positivos (Sensibilidad)")
    axes[0].set_title("Curva ROC")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # 2 — Curva Precision-Recall
    prec, rec, _ = precision_recall_curve(labels, probs)
    axes[1].plot(rec, prec, color="darkorange", lw=2)
    axes[1].set_xlabel("Recall (Sensibilidad)")
    axes[1].set_ylabel("Precisión")
    axes[1].set_title("Curva Precision-Recall")
    axes[1].grid(True, alpha=0.3)

    # 3 — Matriz de confusión
    cm = np.array([[metricas["tn"], metricas["fp"]],
                   [metricas["fn"], metricas["tp"]]])
    im = axes[2].imshow(cm, interpolation="nearest", cmap="Blues")
    axes[2].set_title("Matriz de Confusión")
    axes[2].set_xlabel("Predicción")
    axes[2].set_ylabel("Valor Real")
    axes[2].set_xticks([0,1]); axes[2].set_xticklabels(["No IAM","IAM"])
    axes[2].set_yticks([0,1]); axes[2].set_yticklabels(["No IAM","IAM"])
    for i in range(2):
        for j in range(2):
            axes[2].text(j, i, str(cm[i,j]),
                        ha="center", va="center",
                        color="white" if cm[i,j] > cm.max()/2 else "black",
                        fontsize=16, fontweight="bold")
    plt.colorbar(im, ax=axes[2])

    plt.tight_layout()
    plt.savefig("resultados/evaluacion.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("\nGráfica guardada en: resultados/evaluacion.png")


# ─── Punto de entrada ────────────────────────────────────────────────
if __name__ == "__main__":
    _, _, test_loader = obtener_dataloaders(batch_size=32)
    modelo  = cargar_modelo()
    probs, labels = obtener_predicciones(modelo, test_loader)
    metricas = calcular_metricas(probs, labels)
    graficar_resultados(probs, labels, metricas)