import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
import os
import time

from dataset import obtener_dataloaders
from model import ResNet1D

# ─── Configuración ──────────────────────────────────────────────────
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS      = 50
BATCH_SIZE  = 32
LR          = 1e-3
RUTA_MODELO = "models/mejor_modelo.pt"

os.makedirs("models", exist_ok=True)


# ─── Peso para clase positiva (IAM) ─────────────────────────────────
def calcular_peso_iam(train_loader):
    """
    Calcula el peso para la clase IAM para compensar el desbalance.
    Si hay 3x más negativos que positivos, el peso será ~3.0,
    haciendo que los errores en casos IAM pesen más en la pérdida.
    """
    total = positivos = 0
    for _, etiquetas in train_loader:
        total     += len(etiquetas)
        positivos += etiquetas.sum().item()
    negativos = total - positivos
    peso = negativos / positivos
    print(f"Peso clase IAM : {peso:.3f}  "
          f"(negativos={int(negativos)}, positivos={int(positivos)})")
    return torch.tensor([peso], dtype=torch.float32).to(DEVICE)


# ─── Un epoch de entrenamiento ───────────────────────────────────────
def entrenar_epoch(modelo, loader, criterio, optimizador):
    modelo.train()
    perdida_total = 0.0

    for señales, etiquetas in loader:
        señales  = señales.to(DEVICE)
        etiquetas = etiquetas.to(DEVICE).unsqueeze(1)  # (batch, 1)

        optimizador.zero_grad()
        salida  = modelo(señales)
        perdida = criterio(salida, etiquetas)
        perdida.backward()
        nn.utils.clip_grad_norm_(modelo.parameters(), max_norm=1.0)
        optimizador.step()

        perdida_total += perdida.item()

    return perdida_total / len(loader)


# ─── Un epoch de validación ──────────────────────────────────────────
def validar_epoch(modelo, loader, criterio):
    modelo.eval()
    perdida_total = 0.0
    correctos = total = 0

    with torch.no_grad():
        for señales, etiquetas in loader:
            señales   = señales.to(DEVICE)
            etiquetas = etiquetas.to(DEVICE).unsqueeze(1)

            salida  = modelo(señales)
            perdida = criterio(salida, etiquetas)
            perdida_total += perdida.item()

            predicciones = (torch.sigmoid(salida) >= 0.5).float()
            correctos += (predicciones == etiquetas).sum().item()
            total     += len(etiquetas)

    accuracy = correctos / total * 100
    return perdida_total / len(loader), accuracy


# ─── Loop principal de entrenamiento ────────────────────────────────
def entrenar():
    print(f"Dispositivo: {DEVICE}\n")

    # Datos
    train_loader, val_loader, _ = obtener_dataloaders(BATCH_SIZE)

    # Modelo
    modelo = ResNet1D().to(DEVICE)

    # Pérdida con peso para clase IAM
    peso_iam = calcular_peso_iam(train_loader)
    criterio = nn.BCEWithLogitsLoss(pos_weight=peso_iam)

    # Optimizador y scheduler
    optimizador = Adam(modelo.parameters(), lr=LR, weight_decay=1e-4)
    scheduler   = ReduceLROnPlateau(optimizador, mode="min",
                                    patience=5, factor=0.5)

    mejor_perdida_val = float("inf")
    historial = []

    print(f"{'Epoch':>5} {'T.Loss':>8} {'V.Loss':>8} {'V.Acc':>7} {'Tiempo':>8}")
    print("─" * 45)

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()

        perdida_train = entrenar_epoch(modelo, train_loader, criterio, optimizador)
        perdida_val, accuracy_val = validar_epoch(modelo, val_loader, criterio)
        scheduler.step(perdida_val)

        elapsed = time.time() - t0
        historial.append({
            "epoch": epoch,
            "train_loss": perdida_train,
            "val_loss": perdida_val,
            "val_acc": accuracy_val
        })

        print(f"{epoch:>5} {perdida_train:>8.4f} {perdida_val:>8.4f} "
              f"{accuracy_val:>6.2f}% {elapsed:>7.1f}s")

        # Guardar el mejor modelo
        if perdida_val < mejor_perdida_val:
            mejor_perdida_val = perdida_val
            torch.save({
                "epoch": epoch,
                "model_state_dict": modelo.state_dict(),
                "optimizer_state_dict": optimizador.state_dict(),
                "val_loss": perdida_val,
                "val_acc": accuracy_val
            }, RUTA_MODELO)
            print(f"        ✅ Modelo guardado (val_loss={perdida_val:.4f})")

    print(f"\nEntrenamiento completado.")
    print(f"Mejor val_loss: {mejor_perdida_val:.4f}")
    print(f"Modelo guardado en: {RUTA_MODELO}")
    return historial


# ─── Punto de entrada ────────────────────────────────────────────────
if __name__ == "__main__":
    entrenar()