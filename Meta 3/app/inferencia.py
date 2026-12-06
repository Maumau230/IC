"""
Inferencia da app RoadSafe (sem codigo de interface, para poder ser testada separadamente).

O modelo guardado (modelo/roadsafe_model.keras) recebe uma imagem RGB com valores 0-255 e tamanho
(img_size, img_size); o pre-processamento da rede esta DENTRO do modelo. Aqui so e preciso:
  1. abrir a imagem, corrigir a orientacao EXIF e converter para RGB;
  2. redimensionar com tf.image.resize (EXATAMENTE a mesma funcao usada no treino);
  3. chamar o modelo.
"""
import io
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow import keras

PASTA_MODELO = Path(__file__).resolve().parent / "modelo"


def carregar_artefactos(pasta=PASTA_MODELO):
    """Devolve (modelo, configuracao). A configuracao tem as classes, o tamanho de entrada e as metricas."""
    pasta = Path(pasta)
    cfg = json.loads((pasta / "classes.json").read_text(encoding="utf-8"))
    modelo = keras.models.load_model(pasta / "roadsafe_model.keras", compile=False)
    return modelo, cfg


def preparar_imagem(dados: bytes, img_size: int):
    """Bytes de um ficheiro de imagem -> (imagem PIL para mostrar, array float32 (img_size, img_size, 3) em 0-255)."""
    im = Image.open(io.BytesIO(dados))
    im = ImageOps.exif_transpose(im).convert("RGB")
    arr = np.asarray(im, dtype=np.uint8)
    return im, tf.image.resize(arr, (img_size, img_size)).numpy()


def prever(modelo, arrays):
    """Lista de arrays preparados -> matriz (n_imagens, n_classes) de probabilidades."""
    lote = np.stack(arrays).astype("float32")
    probs = modelo(lote, training=False).numpy()
    return probs / probs.sum(axis=1, keepdims=True)
