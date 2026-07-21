import torch
import torch.nn as nn

# ─── Bloque Residual ────────────────────────────────────────────────
class BloqueResidual(nn.Module):
    """
    Bloque básico de la ResNet 1D.
    Contiene dos capas convolucionales con conexión residual (skip connection).
    La conexión residual permite que el gradiente fluya directamente
    hacia atrás durante el entrenamiento, evitando el problema de
    gradientes que desaparecen en redes profundas.
    """
    def __init__(self, canales_entrada, canales_salida, stride=1):
        super().__init__()

        self.conv1 = nn.Conv1d(
            canales_entrada, canales_salida,
            kernel_size=15, stride=stride, padding=7, bias=False
        )
        self.bn1   = nn.BatchNorm1d(canales_salida)
        self.relu  = nn.ReLU(inplace=True)
        self.drop  = nn.Dropout(p=0.2)

        self.conv2 = nn.Conv1d(
            canales_salida, canales_salida,
            kernel_size=15, stride=1, padding=7, bias=False
        )
        self.bn2   = nn.BatchNorm1d(canales_salida)

        # Ajuste dimensional si entrada y salida tienen distinto tamaño
        self.shortcut = nn.Sequential()
        if stride != 1 or canales_entrada != canales_salida:
            self.shortcut = nn.Sequential(
                nn.Conv1d(canales_entrada, canales_salida,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(canales_salida)
            )

    def forward(self, x):
        residuo = self.shortcut(x)

        x = self.relu(self.bn1(self.conv1(x)))
        x = self.drop(x)
        x = self.bn2(self.conv2(x))

        x = self.relu(x + residuo)  # suma residual
        return x


# ─── Arquitectura ResNet 1D completa ────────────────────────────────
class ResNet1D(nn.Module):
    """
    Red neuronal convolucional residual para clasificación de ECG.
    
    Entrada : (batch, 12, 5000)  — 12 derivaciones, 5000 muestras
    Salida  : (batch, 1)         — probabilidad de IAM (0 a 1)
    
    Basada en: Ribeiro et al. (2020), Nature Communications.
    """
    def __init__(self):
        super().__init__()

        # Capa de entrada: extrae características iniciales de la señal
        self.entrada = nn.Sequential(
            nn.Conv1d(12, 64, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        )

        # Bloques residuales — cada grupo duplica los canales
        # y reduce a la mitad la longitud temporal (stride=2)
        self.capa1 = self._hacer_capa(64,  64,  bloques=2, stride=1)
        self.capa2 = self._hacer_capa(64,  128, bloques=2, stride=2)
        self.capa3 = self._hacer_capa(128, 256, bloques=2, stride=2)
        self.capa4 = self._hacer_capa(256, 512, bloques=2, stride=2)

        # Clasificador final
        self.cabeza = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),   # colapsa dimensión temporal → (batch, 512, 1)
            nn.Flatten(),              # → (batch, 512)
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(256, 1)          # → (batch, 1) logit sin sigmoid
        )

    def _hacer_capa(self, entrada, salida, bloques, stride):
        capas = [BloqueResidual(entrada, salida, stride=stride)]
        for _ in range(1, bloques):
            capas.append(BloqueResidual(salida, salida, stride=1))
        return nn.Sequential(*capas)

    def forward(self, x):
        x = self.entrada(x)
        x = self.capa1(x)
        x = self.capa2(x)
        x = self.capa3(x)
        x = self.capa4(x)
        x = self.cabeza(x)
        return x


# ─── Prueba rápida ───────────────────────────────────────────────────
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}")

    modelo = ResNet1D().to(device)

    # Simular un batch de 4 ECGs
    x = torch.randn(4, 12, 5000).to(device)
    salida = modelo(x)

    print(f"Shape entrada : {x.shape}")
    print(f"Shape salida  : {salida.shape}")

    # Contar parámetros entrenables
    params = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    print(f"Parámetros    : {params:,}")
    print(f"\n✅ model.py funcionando correctamente")