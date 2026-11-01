# ==============================================================================
# GUIA DE ESTUDO & DEFESA ORAL - GERAR MATRIZ CNN_B
# Unidade Curricular: Inteligencia Computacional (LEI - 26/27)
# ==============================================================================
# Script utilitario independente: carrega o modelo previamente treinado e gravado
# em disco (.keras) e avalia-o sobre o conjunto de teste de 917 imagens.
# Gera as matrizes de confusao de alta resolucao com nomes curtos para o relatorio.
# ==============================================================================

from pathlib import Path
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
import keras

DATA_DIR = "Road Issues"
MODEL = "Resultados/Modelos/CNN_B.keras"
OUT = Path("Resultados/Matrizes")

# A mesma SEED=42 e divisao garantem que o conjunto de teste e rigorosamente
# o mesmo 15% (917 imagens) que o modelo viu no treino original.
SEED, IMG_SIZE, BATCH = 42, (128, 128), 32


def carregar(path, label):
    """Carrega o ficheiro de imagem e redimensiona para 128x128."""
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    return tf.image.resize(img, IMG_SIZE), label


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    modelo_path = MODEL
    # Se o modelo nao estiver na pasta Modelos, tenta na raiz de Resultados
    if not Path(modelo_path).exists() and Path("Resultados/CNN_B.keras").exists():
        modelo_path = "Resultados/CNN_B.keras"

    d = Path(DATA_DIR)
    classes = sorted(p.name for p in d.iterdir() if p.is_dir())
    paths, labels = [], []
    for i, c in enumerate(classes):
        for p in (d / c).rglob("*"):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                paths.append(str(p))
                labels.append(i)
    paths, labels = np.array(paths), np.array(labels)

    # Replicacao exata dos splits: 70% treino, 15% validacao, 15% teste
    _, p_tmp, _, y_tmp = train_test_split(paths, labels, test_size=0.30, stratify=labels, random_state=SEED)
    _, p_te, _, y_te = train_test_split(p_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)
    print("Amostras no conjunto de teste independente:", len(p_te))

    # deterministic=True garante que a ordem das imagens nao e alterada
    ds = tf.data.Dataset.from_tensor_slices((p_te, y_te)).map(carregar, deterministic=True).batch(BATCH)
    
    # Carregamento do modelo treinado
    model = keras.models.load_model(modelo_path)
    
    # Previsoes probabilísticas -> argmax escolhe o indice da classe com maior probabilidade
    pred = model.predict(ds, verbose=0).argmax(axis=1)

    # Nomes mais curtos para caberem nos eixos do grafico sem sobreposicao de texto
    curto = [c.replace(" Issues", "").replace(" issues", "") for c in classes]
    
    # 1. Matriz com contagens inteiras absolutas (values_format='d')
    # 2. Matriz com percentagens normalizadas por linha (normalize='true', formato '.2f')
    for norm, suf, fmt in [(None, "", "d"), ("true", "_Normalizada", ".2f")]:
        cm = confusion_matrix(y_te, pred, normalize=norm)
        fig, ax = plt.subplots(figsize=(7.5, 6.5))
        ConfusionMatrixDisplay(cm, display_labels=curto).plot(
            ax=ax, xticks_rotation=30, colorbar=False, values_format=fmt, cmap="Blues")
        ax.set_title("Matriz de confusao: CNN_B (conjunto de teste)")
        ax.set_xlabel("Classe prevista")
        ax.set_ylabel("Classe real")
        plt.tight_layout()
        plt.savefig(OUT / f"Matriz_Confusao_CNN_B{suf}.png", dpi=200)
        plt.close()
    print("Guardado em", OUT)


if __name__ == "__main__":
    main()