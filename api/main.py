from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import torch
import numpy as np
import wfdb
import tempfile
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from model   import ResNet1D
from dataset import filtro_pasabanda, normalizar
from gradcam import GradCAM1D

# ─── Configuración ──────────────────────────────────────────────────
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RUTA_MODELO = os.path.join(os.path.dirname(__file__), "..", "models", "mejor_modelo.pt")

# ─── Inicializar app ─────────────────────────────────────────────────
app = FastAPI(
    title="Sistema de Apoyo Diagnóstico IAM",
    description="Detección de Infarto Agudo al Miocardio mediante ResNet 1D + Grad-CAM",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Servir archivos estáticos del frontend
app.mount("/static", StaticFiles(directory=os.path.join(
    os.path.dirname(__file__), "..", "web")), name="static")


# ─── Cargar modelo al iniciar ────────────────────────────────────────
modelo    = None
gradcam   = None

@app.on_event("startup")
async def cargar_modelo():
    global modelo, gradcam
    modelo = ResNet1D().to(DEVICE)
    checkpoint = torch.load(RUTA_MODELO, map_location=DEVICE)
    modelo.load_state_dict(checkpoint["model_state_dict"])
    modelo.eval()
    capa_objetivo = modelo.capa4[-1].conv2
    gradcam = GradCAM1D(modelo, capa_objetivo)
    print(f"✅ Modelo cargado en {DEVICE}")


# ─── Endpoints ───────────────────────────────────────────────────────

@app.get("/")
async def raiz():
    """Sirve la interfaz web principal."""
    return FileResponse(os.path.join(
        os.path.dirname(__file__), "..", "web", "index.html"))


@app.get("/health")
async def health():
    """Verifica que el servidor está activo."""
    return {
        "estado"    : "activo",
        "dispositivo": str(DEVICE),
        "modelo"    : "ResNet1D IAM v1.0"
    }


@app.post("/analizar")
async def analizar_ecg(archivo: UploadFile = File(...)):
    """
    Endpoint principal. Recibe un archivo ECG en formato .hea/.dat (WFDB)
    o .npy y retorna:
      - probabilidad de IAM
      - diagnóstico
      - señal preprocesada (12 derivaciones)
      - mapa Grad-CAM
    """
    if modelo is None:
        raise HTTPException(status_code=503, detail="Modelo no cargado")

    # Guardar archivo temporalmente
    sufijo = os.path.splitext(archivo.filename)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=sufijo) as tmp:
        contenido = await archivo.read()
        tmp.write(contenido)
        ruta_tmp = tmp.name

    try:
        # ── Cargar señal ────────────────────────────────────────────
        if sufijo == ".npy":
            # Formato numpy: array (5000, 12) o (12, 5000)
            señal = np.load(ruta_tmp).astype(np.float32)
            if señal.shape[0] == 12:
                señal = señal.T  # → (5000, 12)
        else:
            # Formato WFDB (.hea): se asume que .dat está junto
            ruta_base = ruta_tmp.replace(sufijo, "")
            registro  = wfdb.rdrecord(ruta_base)
            señal     = registro.p_signal.astype(np.float32)

        # Verificar dimensiones
        if señal.shape != (5000, 12):
            raise HTTPException(
                status_code=422,
                detail=f"Shape incorrecto: {señal.shape}. Se esperaba (5000, 12)"
            )

        # ── Preprocesar ─────────────────────────────────────────────
        señal = filtro_pasabanda(señal)
        señal = normalizar(señal)

        # ── Tensor para el modelo ───────────────────────────────────
        señal_np     = señal.T.astype(np.float32)          # (12, 5000)
        señal_tensor = torch.tensor(señal_np).unsqueeze(0) # (1, 12, 5000)

        # ── Inferencia + Grad-CAM ───────────────────────────────────
        mapa, prob = gradcam.generar_mapa(señal_tensor)

        # ── Preparar respuesta ──────────────────────────────────────
        if prob >= 0.5:
            diagnostico = "IAM DETECTADO"
            nivel       = "alto"
        elif prob >= 0.3:
            diagnostico = "SOSPECHA DE IAM"
            nivel       = "medio"
        else:
            diagnostico = "SIN INDICIOS DE IAM"
            nivel       = "bajo"

        return {
            "probabilidad" : round(float(prob) * 100, 2),
            "diagnostico"  : diagnostico,
            "nivel_riesgo" : nivel,
            "señal"        : señal_np.tolist(),      # (12, 5000)
            "gradcam"      : mapa.tolist(),           # (5000,)
            "derivaciones" : [
                "I","II","III","AVR","AVL","AVF",
                "V1","V2","V3","V4","V5","V6"
            ]
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(ruta_tmp)


# ─── Punto de entrada ────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)