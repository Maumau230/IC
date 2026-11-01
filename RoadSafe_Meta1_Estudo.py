# ==============================================================================
# GUIA DE ESTUDO & DEFESA ORAL - ROADSAFE META 1
# Unidade Curricular: Inteligencia Computacional (LEI - 26/27)
# ==============================================================================
# Este ficheiro e uma copia anotada do RoadSafe_Meta1.py criada para preparacao
# da defesa com os docentes. Contem explicacoes detalhadas de cada funcao,
# das decisoes tecnicas e das questoes tipicas que os professores costumam colocar.
# ==============================================================================

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

# Metricas do Scikit-Learn:
# O enunciado pede especificamente: Accuracy, Recall (Sensibilidade),
# Especificidade, F1-Score e AUC (Area Under ROC).
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

# Importacao direta do Keras 3.x
import keras
from keras import layers

# ==============================================================================
# 1. CONSTANTES E HIPER-PARAMETROS GLOBAIS
# ==============================================================================
PASTA_DADOS = "Road Issues"       # Pasta com as imagens organizadas por subpastas (classes)
PASTA_SAIDA = Path("Resultados")  # Diretorio principal onde sao gravados os artefactos

# Subpastas para manter o projeto organizado
PASTA_CURVAS = PASTA_SAIDA / "Curvas"
PASTA_MATRIZES = PASTA_SAIDA / "Matrizes"
PASTA_RELATORIOS = PASTA_SAIDA / "Relatorios"
PASTA_MODELOS = PASTA_SAIDA / "Modelos"

# PERGUNTA DE DEFESA: "Porque fixaram uma SEED?"
# RESPOSTA: A SEED (42) garante a reprodutibilidade dos resultados. Divisoes de
# treino/teste, inicializacao de pesos e shuffles serao identicos em qualquer execucao.
SEED = 42

# PERGUNTA DE DEFESA: "Porque redimensionaram para 128x128?"
# RESPOSTA: Compromisso entre resolucao espacial e custo computacional. Imagens
# originais de camara sao muito pesadas para treino no CPU/GPU da faculdade;
# 128x128 preserva detalhes suficientes de buracos e sinais sem esgotar memoria RAM.
TAMANHO_IMG = (128, 128)

BATCH = 32            # 32 imagens processadas por lote (padrao estavel para Adam)
EPOCAS = 40           # Limite maximo de epocas (o EarlyStopping para antes se convergir)
PACIENCIA = 8         # Numero de epocas consecutivas sem melhoria na val_loss antes de travar o treino
POTENCIA_PESOS = 1.0  # 1.0 = pesos balanced normais; 0.5 = suavizado (raiz quadrada)

# Modelos a treinar nesta ronda com pesos de classe (_cw = class weights)
A_CORRER = ["MLP_B_cw", "CNN_A_cw", "CNN_B_cw"]


# ==============================================================================
# 2. CARREGAMENTO E PIPELINE DE DADOS (tf.data)
# ==============================================================================

def listar_imagens(pasta):
    """
    Percorre as subpastas da pasta principal e recolhe os ficheiros .jpg/.png.
    Devolve:
      - classes: lista alfabetica com os nomes das pastas (labels de texto)
      - caminhos: array numpy com caminhos completos dos ficheiros
      - rotulos: array numpy com indices numericos [0, 1, 2, 3, 4] correspondentes
    """
    pasta = Path(pasta)
    classes = sorted(d.name for d in pasta.iterdir() if d.is_dir())
    caminhos, rotulos = [], []
    for i, nome_classe in enumerate(classes):
        for f in (pasta / nome_classe).rglob("*"):
            if f.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                caminhos.append(str(f))
                rotulos.append(i)
    return classes, np.array(caminhos), np.array(rotulos)


def carregar(caminho, rotulo):
    """
    Funcao pura de I/O em TensorFlow:
    1. tf.io.read_file: le os bytes do disco.
    2. decode_image: descodifica para tensor RGB (channels=3). expand_animations=False evita tensores 4D se houver gif.
    3. resize: redimensiona bilinearmente para (128, 128).
    """
    img = tf.io.read_file(caminho)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, TAMANHO_IMG)
    return img, rotulo


def criar_dataset(caminhos, rotulos, treino=False):
    """
    PERGUNTA DE DEFESA: "Como funciona o pipeline tf.data e porque e melhor que carregar tudo em RAM?"
    RESPOSTA: O tf.data carrega e descodifica as imagens a medida que os lotes sao
    necessarios (lazy loading). Se carregassemos 6000 imagens RGB descompactadas
    em matrizes numpy, o consumo de RAM disparava.
    
    Explicacao dos metodos:
      - shuffle: baralha a ordem das imagens a cada epoca (apenas no treino).
      - map com AUTOTUNE: paraleliza a leitura e redimensionamento das imagens.
      - deterministic=not treino: no teste e validacao, garante ordem 100% estrita para
        bater com os rotulos reais na matriz de confusao!
      - batch(32): agrupa em lotes.
      - prefetch(AUTOTUNE): enquanto a GPU/CPU processa o lote atual, o disco ja prepara o proximo.
    """
    ds = tf.data.Dataset.from_tensor_slices((caminhos, rotulos))
    if treino:
        ds = ds.shuffle(
            buffer_size=len(caminhos), seed=SEED, reshuffle_each_iteration=True
        )
    ds = ds.map(carregar, num_parallel_calls=tf.data.AUTOTUNE, deterministic=not treino)
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)


def preparar_splits(caminhos, rotulos):
    """
    PERGUNTA DE DEFESA: "Como dividiram o dataset e o que significa 'stratify'?"
    RESPOSTA:
      - 70% Treino: usado pelo algoritmo para atualizar pesos sinapticos.
      - 15% Validacao: usado para monitorizar overfitting e disparar o EarlyStopping.
      - 15% Teste: dados independentes nunca vistos, usados APENAS na avaliacao final.
      - stratify=rotulos: fundamental devido ao desbalanceamento! Garante que as 5 classes
        mantem a mesma proporcao exata em todos os 3 conjuntos (ex: 55% Pothole, 1.7% Illegal Parking).
    """
    x_tr, x_resto, y_tr, y_resto = train_test_split(
        caminhos, rotulos, test_size=0.30, stratify=rotulos, random_state=SEED
    )
    x_val, x_te, y_val, y_te = train_test_split(
        x_resto, y_resto, test_size=0.50, stratify=y_resto, random_state=SEED
    )
    return (x_tr, y_tr), (x_val, y_val), (x_te, y_te)


# ==============================================================================
# 3. CONSTRUCAO DOS MODELOS (MLP vs CNN)
# ==============================================================================

def compilar(modelo, lr):
    """
    PERGUNTA DE DEFESA: "Porque Adam e sparse_categorical_crossentropy?"
    RESPOSTA:
      - Adam: otimizador adaptativo eficiente com momentum individual para cada peso.
      - sparse_categorical_crossentropy: calcula a entropia cruzada para classificacao
        multiclasse quando as classes sao inteiros (0 a 4) em vez de one-hot vectors,
        poupando memoria.
    """
    modelo.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return modelo


def criar_mlp(n_classes, camadas_ocultas, dropout, lr, nome):
    """
    PERGUNTA DE DEFESA: "Como funciona o MLP para imagens e porque teve pior desempenho?"
    RESPOSTA:
      - Rescaling(1/255): normaliza os pixeis de [0, 255] para [0, 1].
      - Flatten: achata a matriz (128, 128, 3) num vetor unidimensional de 49.152 valores.
      - Camadas Dense: ligacoes fully-connected com ativacao ReLU.
      - Dropout: desliga aleatoriamente uma percentagem de neuronios para combater overfitting.
      - Limitaçao principal: O Flatten destroi a estrutura 2D/espacial da imagem. O MLP tem de
        aprender relacoes sem saber a vizinhanca dos pixeis, gerando milhoes de parametros (25 milhoes)
        mas com fraca capacidade de generalizacao em visao por computador.
    """
    m = keras.Sequential(name=nome)
    m.add(layers.Input(TAMANHO_IMG + (3,)))
    m.add(layers.Rescaling(1.0 / 255))
    m.add(layers.Flatten())
    for neuronios in camadas_ocultas:
        m.add(layers.Dense(neuronios, activation="relu"))
        m.add(layers.Dropout(dropout))
    m.add(layers.Dense(n_classes, activation="softmax"))
    return compilar(m, lr)


def criar_cnn(n_classes, filtros, dropout, lr, nome, augment=True, batchnorm=False):
    """
    PERGUNTA DE DEFESA: "Explica a arquitetura da CNN_B."
    RESPOSTA:
      1. Data Augmentation (RandomFlip, RandomRotation, RandomZoom): cria variacoes
         sinteticas das imagens para a rede nao memorizar amostras fixas.
      2. Conv2D(3x3, ReLU): aplica filtros convolucionais para extrair padroes visuais
         (bordas, texturas, formas de buracos e sinais).
      3. BatchNormalization: normaliza as saidas da convolucao dentro de cada batch,
         estabilizando o treino e permitindo convergencia mais rapida.
      4. MaxPooling2D: reduz as dimensoes espaciais para metade (subamostragem), mantendo
         as ativacoes mais fortes e diminuindo o numero de calculos.
      5. GlobalAveragePooling2D: calcula a media de cada mapa de caracteristicas,
         reduzindo o volume diretamente para um vetor de tamanho igual ao numero de filtros (ex: 256).
         Evita o aumento explosivo de parametros que o Flatten causaria!
      6. Dense + Dropout: camada de decisao com regularizacao.
      7. Dense(5, Softmax): produz uma distribuicao de probabilidade sobre as 5 classes.
    """
    m = keras.Sequential(name=nome)
    m.add(layers.Input(TAMANHO_IMG + (3,)))
    if augment:
        m.add(layers.RandomFlip("horizontal"))
        m.add(layers.RandomRotation(0.05))
        m.add(layers.RandomZoom(0.1))
    m.add(layers.Rescaling(1.0 / 255))
    for f in filtros:
        m.add(layers.Conv2D(f, 3, padding="same", activation="relu"))
        if batchnorm:
            m.add(layers.BatchNormalization())
        m.add(layers.MaxPooling2D())
    m.add(layers.GlobalAveragePooling2D())
    m.add(layers.Dense(128, activation="relu"))
    m.add(layers.Dropout(dropout))
    m.add(layers.Dense(n_classes, activation="softmax"))
    return compilar(m, lr)


def obter_modelos(n_classes):
    """
    Catalogo de modelos para as duas rondas de experiencias:
      - Ronda 1: Sem pesos de classe (baseline).
      - Ronda 2: Com class_weights (para combater o desbalanceamento das classes raras).
    """
    return {
        # Ronda 1 (sem pesos)
        "MLP_A": (lambda: criar_mlp(n_classes, [256, 128], 0.3, 1e-3, "MLP_A"), False),
        "MLP_B": (lambda: criar_mlp(n_classes, [512, 256, 128], 0.4, 5e-4, "MLP_B"), False),
        "CNN_A": (lambda: criar_cnn(n_classes, [32, 64, 128], 0.4, 1e-3, "CNN_A"), False),
        "CNN_B": (
            lambda: criar_cnn(n_classes, [32, 64, 128, 256], 0.4, 5e-4, "CNN_B", batchnorm=True),
            False,
        ),
        # Ronda 2 (com pesos de classe)
        "MLP_B_cw": (lambda: criar_mlp(n_classes, [512, 256, 128], 0.4, 5e-4, "MLP_B_cw"), True),
        "CNN_A_cw": (lambda: criar_cnn(n_classes, [32, 64, 128], 0.4, 1e-3, "CNN_A_cw"), True),
        "CNN_B_cw": (
            lambda: criar_cnn(n_classes, [32, 64, 128, 256], 0.4, 5e-4, "CNN_B_cw", batchnorm=True),
            True,
        ),
    }


# ==============================================================================
# 4. METRICAS E AVALIACAO (EXIGIDAS NO ENUNCIADO)
# ==============================================================================

def avaliar(modelo, ds_teste, y_true, classes):
    """
    PERGUNTA DE DEFESA: "Como calcularam a especificidade e a AUC para 5 classes?"
    RESPOSTA:
      - Especificidade: Foi calculada em modo One-vs-Rest (OvR) para cada classe:
          TN = Total - TP - FN - FP
          Especificidade = TN / (TN + FP)
        Depois faz-se a media aritmetica (macro avg) das 5 classes.
      - AUC (Area Under Curve): Usamos roc_auc_score com multi_class='ovr' e average='macro'.
        Calcula a curva ROC de cada classe contra todas as outras e faz a media.
      - Macro vs Weighted: A media MACRO da o mesmo peso a cada classe, sendo ideal
        para expor problemas nas classes raras (Mixed, Illegal Parking). A accuracy
        ou media weighted mascaram o mau desempenho porque 55% dos dados sao Potholes.
    """
    probs = modelo.predict(ds_teste, verbose=0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    previsto = probs.argmax(axis=1)
    cm = confusion_matrix(y_true, previsto)

    n_classes = len(classes)
    especificidades = []
    for i in range(n_classes):
        tp = cm[i, i]
        fn = cm[i].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp
        especificidades.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)

    metricas = {
        "accuracy": float(accuracy_score(y_true, previsto)),
        "recall_macro": float(recall_score(y_true, previsto, average="macro", zero_division=0)),
        "especificidade_macro": float(np.mean(especificidades)),
        "f1_macro": float(f1_score(y_true, previsto, average="macro", zero_division=0)),
        "auc_macro_ovr": float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro")),
    }
    recall_por_classe = {
        f"recall_{c}": float(cm[i, i] / cm[i].sum()) if cm[i].sum() > 0 else 0.0
        for i, c in enumerate(classes)
    }
    return metricas, recall_por_classe, cm, previsto


def guardar_curvas(hist, nome, pasta_curvas):
    """Gera o grafico com evolucao da Loss e Accuracy ao longo das epocas."""
    epocas = range(1, len(hist.history["loss"]) + 1)
    fig, eixos = plt.subplots(1, 2, figsize=(10, 4))

    for eixo, chave, titulo in [
        (eixos[0], "loss", "Loss"),
        (eixos[1], "accuracy", "Accuracy"),
    ]:
        eixo.plot(epocas, hist.history[chave], label="Treino")
        eixo.plot(epocas, hist.history["val_" + chave], label="Validacao")
        eixo.set_title(f"{nome}: {titulo}")
        eixo.set_xlabel("Epoca")
        eixo.set_ylabel(titulo)
        eixo.grid(True, linestyle="--", alpha=0.5)
        eixo.legend()

    plt.tight_layout()
    plt.savefig(pasta_curvas / f"Curvas_{nome}.png", dpi=150)
    plt.close()


def guardar_matrizes(nome, y_true, previsto, classes, pasta_matrizes):
    """
    Guarda 2 versoes da Matriz de Confusao:
      1. Contagens absolutas (valores inteiros inteiros 'd').
      2. Normalizada por linha ('true' com 2 casas decimais), mostrando a percentagem de acerto de cada classe.
    """
    rotulos_curtos = [c.replace(" Issues", "").replace(" issues", "") for c in classes]

    for normalizar, sufixo, formato in [(None, "", "d"), ("true", "_Normalizada", ".2f")]:
        cm = confusion_matrix(y_true, previsto, normalize=normalizar)
        fig, ax = plt.subplots(figsize=(7.5, 6.5))
        ConfusionMatrixDisplay(cm, display_labels=rotulos_curtos).plot(
            ax=ax, xticks_rotation=30, colorbar=False, values_format=formato, cmap="Blues"
        )
        ax.set_title(f"Matriz de confusao - {nome} (teste)")
        ax.set_xlabel("Classe prevista")
        ax.set_ylabel("Classe real")
        plt.tight_layout()
        plt.savefig(pasta_matrizes / f"Matriz_Confusao_{nome}{sufixo}.png", dpi=150)
        plt.close()


def prever_imagem(modelo_ou_caminho, caminho_imagem, classes):
    """Funcao utilitaria para aplicar o modelo a uma fotografia externa nova."""
    if isinstance(modelo_ou_caminho, (str, Path)):
        modelo = keras.models.load_model(modelo_ou_caminho)
    else:
        modelo = modelo_ou_caminho

    img, _ = carregar(caminho_imagem, 0)
    probs = modelo.predict(tf.expand_dims(img, 0), verbose=0)[0]
    i = int(np.argmax(probs))
    return classes[i], float(probs[i])


# ==============================================================================
# 5. PIPELINE PRINCIPAL (main)
# ==============================================================================

def main():
    for pasta in [PASTA_SAIDA, PASTA_CURVAS, PASTA_MATRIZES, PASTA_RELATORIOS, PASTA_MODELOS]:
        pasta.mkdir(parents=True, exist_ok=True)

    keras.utils.set_random_seed(SEED)

    # 1. Carregamento e analise de classes
    classes, caminhos, rotulos = listar_imagens(PASTA_DADOS)
    n_classes = len(classes)
    print(f"{len(caminhos)} imagens encontradas, {n_classes} classes: {classes}")

    contagem = pd.Series(rotulos).map(dict(enumerate(classes))).value_counts()
    print("\nImagens por classe:")
    print(contagem)
    contagem.to_csv(PASTA_RELATORIOS / "Distribuicao_Classes.csv")

    # 2. Divisao estratificada
    (x_tr, y_tr), (x_val, y_val), (x_te, y_te) = preparar_splits(caminhos, rotulos)
    print(f"\nTreino={len(x_tr)}  Validacao={len(x_val)}  Teste={len(x_te)}")

    ds_treino = criar_dataset(x_tr, y_tr, treino=True)
    ds_val = criar_dataset(x_val, y_val, treino=False)
    ds_teste = criar_dataset(x_te, y_te, treino=False)

    # 3. Calculo de pesos das classes:
    # Formula scikit-learn balanced: N_total / (N_classes * N_classe_i)
    # Penaliza mais os erros nas classes com poucas imagens (ex: Illegal Parking peso ~11.7)
    pesos = compute_class_weight(
        class_weight="balanced", classes=np.arange(n_classes), y=y_tr
    )
    pesos_classe = {i: float(pesos[i] ** POTENCIA_PESOS) for i in range(n_classes)}
    print("\nPesos por classe:")
    for i, nome_classe in enumerate(classes):
        print(f"  {nome_classe}: {pesos_classe[i]:.3f}")
    pd.Series({classes[i]: pesos_classe[i] for i in range(n_classes)}).to_csv(
        PASTA_RELATORIOS / "Pesos_Classe.csv"
    )

    modelos_disponiveis = obter_modelos(n_classes)
    resultados = []

    # 4. Treino e avaliacao em loop
    for nome, (construir, com_pesos) in modelos_disponiveis.items():
        if nome not in A_CORRER:
            continue

        print(f"\n===== {nome} (pesos de classe: {com_pesos}) =====")
        modelo = construir()
        modelo.summary()

        hist = modelo.fit(
            ds_treino,
            validation_data=ds_val,
            epochs=EPOCAS,
            class_weight=pesos_classe if com_pesos else None,
            shuffle=False,  # O shuffle ja e gerido eficientemente pelo tf.data
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=PACIENCIA, restore_best_weights=True
                )
            ],
            verbose=2,
        )

        metricas, recall_por_classe, cm, previsto = avaliar(modelo, ds_teste, y_te, classes)
        print("\nMetricas no teste:", metricas)
        relatorio = classification_report(
            y_te, previsto, target_names=classes, digits=3, zero_division=0
        )
        print("\nRelatorio de Classificacao:\n", relatorio)
        (PASTA_RELATORIOS / f"Relatorio_{nome}.txt").write_text(relatorio, encoding="utf-8")

        guardar_curvas(hist, nome, PASTA_CURVAS)
        guardar_matrizes(nome, y_te, previsto, classes, PASTA_MATRIZES)
        modelo.save(PASTA_MODELOS / f"{nome}.keras")

        resultados.append(
            {
                "modelo": nome,
                "class_weight": com_pesos,
                "parametros": modelo.count_params(),
                "epocas": len(hist.history["loss"]),
                **metricas,
                **recall_por_classe,
            }
        )

        pd.DataFrame(resultados).round(4).to_csv(
            PASTA_RELATORIOS / "Resultados_Ronda2.csv", index=False
        )

    tabela = pd.DataFrame(resultados).round(4)
    print("\nResumo Final:")
    print(tabela.to_string(index=False))


if __name__ == "__main__":
    main()