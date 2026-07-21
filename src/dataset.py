import os
import numpy as np
import pandas as pd
import wfdb
import ast
from scipy.signal import butter, filtfilt
from torch.utils.data import Dataset, DataLoader
import torch

# ─── Configuración global ───────────────────────────────────────────
RUTA_PTBXL = r"D:\Proyecto de residencia_V1\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
FRECUENCIA  = 500      # Hz — usamos la versión de alta resolución
MUESTRAS    = 5000     # 10 segundos × 500 Hz

# Etiquetas de IAM según scp_statements.csv
ETIQUETAS_IAM = [
    'IMI','ASMI','ILMI','AMI','ALMI',
    'INJAS','LMI','INJAL','IPLMI','IPMI',
    'INJIN','INJLA','PMI','INJIL'
]

# ─── Funciones de preprocesamiento ──────────────────────────────────

def filtro_pasabanda(señal, fs=500, low=0.5, high=40.0):
    """
    Elimina ruido de baja frecuencia (movimiento del paciente)
    y alta frecuencia (interferencia eléctrica).
    Rango 0.5–40 Hz conserva toda la información diagnóstica del ECG.
    """
    nyq = fs / 2
    b, a = butter(4, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, señal, axis=0)


def normalizar(señal):
    """
    Normalización por derivación: cada una queda con media 0
    y desviación estándar 1. Hace comparables señales de distintas
    amplitudes.
    """
    media = señal.mean(axis=0)
    std   = señal.std(axis=0)
    std[std == 0] = 1  # evitar división por cero
    return (señal - media) / std


def cargar_señal(ruta_relativa):
    """
    Lee un registro ECG del disco y aplica filtrado + normalización.
    Retorna array de shape (5000, 12).
    """
    ruta = os.path.join(RUTA_PTBXL, ruta_relativa)
    registro = wfdb.rdrecord(ruta)
    señal = registro.p_signal.astype(np.float32)  # (5000, 12)
    señal = filtro_pasabanda(señal)
    señal = normalizar(señal)
    return señal.astype(np.float32)


# ─── Carga del dataframe con etiquetas ──────────────────────────────

def cargar_dataframe():
    """
    Carga ptbxl_database.csv y agrega columna binaria 'es_iam'.
    """
    ruta_csv = os.path.join(RUTA_PTBXL, "ptbxl_database.csv")
    df = pd.read_csv(ruta_csv, index_col="ecg_id")
    df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)

    def tiene_iam(scp_dict):
        return int(any(k in ETIQUETAS_IAM for k in scp_dict.keys()))

    df["es_iam"] = df["scp_codes"].apply(tiene_iam)
    return df


def dividir_dataset(df):
    """
    Usa la columna 'strat_fold' del PTB-XL para dividir:
      - Entrenamiento : folds 1–7  (70%)
      - Validación    : folds 8–9  (15%)  
      - Prueba        : fold  10   (15%)
    Esta división es la estándar recomendada en el paper del PTB-XL.
    """
    train = df[df["strat_fold"] <= 7]
    val   = df[(df["strat_fold"] == 8) | (df["strat_fold"] == 9)]
    test  = df[df["strat_fold"] == 10]
    return train, val, test


# ─── Dataset de PyTorch ──────────────────────────────────────────────

class ECGDataset(Dataset):
    """
    Dataset compatible con DataLoader de PyTorch.
    Cada elemento retorna:
      - señal : tensor (12, 5000) — formato esperado por Conv1d
      - etiqueta: tensor 0 o 1
    """
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        fila   = self.df.iloc[idx]
        señal  = cargar_señal(fila["filename_hr"])
        señal  = torch.tensor(señal, dtype=torch.float32).T  # (12, 5000)
        etiqueta = torch.tensor(fila["es_iam"], dtype=torch.float32)
        return señal, etiqueta


# ─── Función principal para obtener los DataLoaders ─────────────────

def obtener_dataloaders(batch_size=32):
    """
    Retorna los tres DataLoaders listos para entrenamiento.
    """
    df = cargar_dataframe()
    train_df, val_df, test_df = dividir_dataset(df)

    print(f"Entrenamiento : {len(train_df):>5} registros  "
          f"(IAM: {train_df['es_iam'].sum()})")
    print(f"Validación    : {len(val_df):>5} registros  "
          f"(IAM: {val_df['es_iam'].sum()})")
    print(f"Prueba        : {len(test_df):>5} registros  "
          f"(IAM: {test_df['es_iam'].sum()})")

    train_loader = DataLoader(ECGDataset(train_df), batch_size=batch_size,
                              shuffle=True,  num_workers=0, pin_memory=True)
    val_loader   = DataLoader(ECGDataset(val_df),   batch_size=batch_size,
                              shuffle=False, num_workers=0, pin_memory=True)
    test_loader  = DataLoader(ECGDataset(test_df),  batch_size=batch_size,
                              shuffle=False, num_workers=0, pin_memory=True)

    return train_loader, val_loader, test_loader


# ─── Prueba rápida ───────────────────────────────────────────────────

if __name__ == "__main__":
    train_loader, val_loader, test_loader = obtener_dataloaders(batch_size=32)

    # Verificar un batch
    señales, etiquetas = next(iter(train_loader))
    print(f"\nShape del batch : {señales.shape}")   # debe ser (32, 12, 5000)
    print(f"Etiquetas       : {etiquetas[:8]}")
    print(f"Tipo de dato    : {señales.dtype}")
    print(f"\n✅ dataset.py funcionando correctamente")