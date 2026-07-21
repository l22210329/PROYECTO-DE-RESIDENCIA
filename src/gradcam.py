import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import os, sys
sys.path.insert(0, os.path.dirname(__file__))

from model import ResNet1D

# ─── Configuración ──────────────────────────────────────────────────
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RUTA_MODELO = "models/mejor_modelo.pt"

# Nombres clínicos de las 12 derivaciones
DERIVACIONES = ["I","II","III","AVR","AVL","AVF","V1","V2","V3","V4","V5","V6"]


# ─── Clase Grad-CAM 1D ───────────────────────────────────────────────
class GradCAM1D:
    """
    Implementación de Grad-CAM adaptada a señales 1D (ECG).

    Grad-CAM calcula qué regiones temporales de la señal ECG
    influyeron más en la decisión del modelo, generando un
    mapa de calor sobre la señal original.

    Referencia: Selvaraju et al. (2017), adaptado a Conv1D.
    """
    def __init__(self, modelo, capa_objetivo):
        self.modelo        = modelo
        self.capa_objetivo = capa_objetivo
        self.gradientes    = None
        self.activaciones  = None
        self._registrar_hooks()

    def _registrar_hooks(self):
        """
        Registra hooks para capturar activaciones y gradientes
        de la capa convolucional objetivo durante el forward/backward.
        """
        def hook_activacion(module, input, output):
            self.activaciones = output.detach()

        def hook_gradiente(module, grad_input, grad_output):
            self.gradientes = grad_output[0].detach()

        self.capa_objetivo.register_forward_hook(hook_activacion)
        self.capa_objetivo.register_full_backward_hook(hook_gradiente)

    def generar_mapa(self, señal_tensor):
        """
        Genera el mapa de calor Grad-CAM para una señal ECG.

        Parámetros:
            señal_tensor: tensor de shape (1, 12, 5000)

        Retorna:
            mapa_norm : array (5000,) con valores entre 0 y 1
            probabilidad: float — probabilidad de IAM predicha
        """
        self.modelo.eval()
        señal_tensor = señal_tensor.to(DEVICE).requires_grad_(True)

        # Forward pass
        salida = self.modelo(señal_tensor)
        prob   = torch.sigmoid(salida).item()

        # Backward pass sobre la clase IAM
        self.modelo.zero_grad()
        salida.backward()

        # Grad-CAM: promedio global de gradientes × activaciones
        pesos = self.gradientes.mean(dim=2, keepdim=True)  # (1, C, 1)
        mapa  = (pesos * self.activaciones).sum(dim=1)      # (1, L)
        mapa  = F.relu(mapa).squeeze().cpu().numpy()        # (L,)

        # Redimensionar al tamaño original de la señal (5000)
        mapa_resized = np.interp(
            np.linspace(0, len(mapa)-1, 5000),
            np.arange(len(mapa)),
            mapa
        )

        # Normalizar entre 0 y 1
        if mapa_resized.max() > 0:
            mapa_norm = mapa_resized / mapa_resized.max()
        else:
            mapa_norm = mapa_resized

        return mapa_norm, prob


# ─── Cargar modelo ───────────────────────────────────────────────────
def cargar_modelo_gradcam():
    modelo = ResNet1D().to(DEVICE)
    checkpoint = torch.load(RUTA_MODELO, map_location=DEVICE)
    modelo.load_state_dict(checkpoint["model_state_dict"])
    return modelo


# ─── Visualización ───────────────────────────────────────────────────
def visualizar_gradcam(señal_np, mapa, prob, derivacion_idx=1):
    """
    Grafica la señal ECG superpuesta con el mapa de calor Grad-CAM.

    Parámetros:
        señal_np      : array (12, 5000) — señal preprocesada
        mapa          : array (5000,)    — mapa Grad-CAM normalizado
        prob          : float            — probabilidad de IAM
        derivacion_idx: int              — índice de derivación a mostrar (0-11)
    """
    os.makedirs("resultados", exist_ok=True)

    fig, axes = plt.subplots(3, 1, figsize=(16, 10))
    t = np.linspace(0, 10, 5000)  # eje temporal en segundos
    deriv_nombre = DERIVACIONES[derivacion_idx]

    # ── Panel 1: señal original
    axes[0].plot(t, señal_np[derivacion_idx], color="royalblue", lw=0.8)
    axes[0].set_title(f"Señal ECG — Derivación {deriv_nombre}", fontsize=11)
    axes[0].set_ylabel("Amplitud (normalizada)")
    axes[0].grid(True, alpha=0.3)

    # ── Panel 2: mapa de calor Grad-CAM
    axes[1].fill_between(t, mapa, alpha=0.7, color="tomato")
    axes[1].plot(t, mapa, color="darkred", lw=0.8)
    axes[1].set_title("Mapa de activación Grad-CAM", fontsize=11)
    axes[1].set_ylabel("Importancia")
    axes[1].grid(True, alpha=0.3)

    # ── Panel 3: señal coloreada por importancia
    señal_deriv = señal_np[derivacion_idx]
    for i in range(len(t)-1):
        intensidad = mapa[i]
        color = plt.cm.RdYlGn_r(intensidad)
        axes[2].plot(t[i:i+2], señal_deriv[i:i+2], color=color, lw=1.2)

    axes[2].set_title(
        f"ECG con Grad-CAM superpuesto — "
        f"Probabilidad IAM: {prob*100:.1f}%  "
        f"({'IAM DETECTADO ⚠️' if prob >= 0.5 else 'Sin IAM ✅'})",
        fontsize=11
    )
    axes[2].set_ylabel("Amplitud (normalizada)")
    axes[2].set_xlabel("Tiempo (segundos)")
    axes[2].grid(True, alpha=0.3)

    # Barra de color
    sm = plt.cm.ScalarMappable(cmap="RdYlGn_r",
                                norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    plt.colorbar(sm, ax=axes[2], label="Importancia Grad-CAM",
                 orientation="vertical", fraction=0.02)

    plt.suptitle(
        f"Análisis Grad-CAM — Sistema de Apoyo Diagnóstico IAM\n"
        f"Derivación {deriv_nombre} | Prob. IAM: {prob*100:.1f}%",
        fontsize=13, fontweight="bold"
    )
    plt.tight_layout()

    ruta_salida = f"resultados/gradcam_{deriv_nombre}.png"
    plt.savefig(ruta_salida, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Grad-CAM guardado en: {ruta_salida}")


# ─── Prueba rápida ───────────────────────────────────────────────────
if __name__ == "__main__":
    from dataset import cargar_dataframe, cargar_señal
    import ast

    # Cargar un caso IAM de prueba
    df = cargar_dataframe()
    caso_iam = df[df["es_iam"] == 1].iloc[0]

    print(f"Analizando registro: {caso_iam['filename_hr']}")

    # Cargar y preprocesar señal
    señal_np = cargar_señal(caso_iam["filename_hr"])  # (5000, 12)
    señal_np = señal_np.T                              # (12, 5000)
    señal_tensor = torch.tensor(señal_np).unsqueeze(0) # (1, 12, 5000)

    # Inicializar Grad-CAM sobre la última capa convolucional
    modelo = cargar_modelo_gradcam()
    capa_objetivo = modelo.capa4[-1].conv2
    gradcam = GradCAM1D(modelo, capa_objetivo)

    # Generar mapa
    mapa, prob = gradcam.generar_mapa(señal_tensor)

    print(f"Probabilidad IAM : {prob*100:.1f}%")
    print(f"Shape mapa       : {mapa.shape}")

    # Visualizar derivación II (índice 1) — la más usada clínicamente
    visualizar_gradcam(señal_np, mapa, prob, derivacion_idx=1)