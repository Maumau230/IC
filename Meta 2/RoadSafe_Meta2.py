import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import keras
from keras import layers

from SwarmPackagePy import gwo, pso

# ---------- Configuracoes Globais ----------
PASTA_DADOS = "Road Issues"
PASTA_REF_META1 = Path("Resultados/Modelos/CNN_B_cw.keras")
PASTA_SAIDA = Path("Resultados_Meta2")

PASTA_CURVAS = PASTA_SAIDA / "Curvas"
PASTA_MATRIZES = PASTA_SAIDA / "Matrizes"
PASTA_RELATORIOS = PASTA_SAIDA / "Relatorios"
PASTA_MODELOS = PASTA_SAIDA / "Modelos"
PASTA_CONVERGENCIA = PASTA_SAIDA / "Convergencia"

SEED = 42
TAMANHO_IMG = (128, 128)
BATCH = 32

# Configuracao otimizada para execucao rapida no CPU (conforme recomendacao do enunciado)
N_PARTICULAS = 4          # Populacao do enxame
N_ITERACOES = 3           # Iteracoes por algoritmo 
EPOCAS_AVALIACAO = 2      # Epocas por avaliacao da funcao objetivo
FRACAO_DADOS_OTIM = 0.20  # Sub de 850 imagens para busca rapida

#Treino final (protocolo IGUAL para referencia, PSO e GWO)
EPOCAS_TREINO_FINAL = 25
PACIENCIA = 6

# Seeds do treino final de cada configuracao (media +- desvio-padrao no teste).
# [42] = 1 execucao (rapido). Recomendado, se houver tempo: [42, 7, 123]
SEEDS_FINAL = [42]

def listar_imagens(pasta):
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
    img = tf.io.read_file(caminho)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, TAMANHO_IMG)
    return img, rotulo


def criar_dataset(caminhos, rotulos, treino=False, fracao=1.0):
    if fracao < 1.0 and treino:
        # Extrai sub
        _, caminhos, _, rotulos = train_test_split(
            caminhos, rotulos, test_size=fracao, stratify=rotulos, random_state=SEED
        )

    ds = tf.data.Dataset.from_tensor_slices((caminhos, rotulos))
    if treino:
        ds = ds.shuffle(
            buffer_size=len(caminhos), seed=SEED, reshuffle_each_iteration=True
        )
    # deterministic=True: a ordem dos lotes nao depende do escalonamento das threads
    ds = ds.map(carregar, num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)


def preparar_splits(caminhos, rotulos):
    """Divisao identica a Meta I: 70% treino, 15% validacao, 15% teste estratificado."""
    x_tr, x_resto, y_tr, y_resto = train_test_split(
        caminhos, rotulos, test_size=0.30, stratify=rotulos, random_state=SEED
    )
    x_val, x_te, y_val, y_te = train_test_split(
        x_resto, y_resto, test_size=0.50, stratify=y_resto, random_state=SEED
    )
    return (x_tr, y_tr), (x_val, y_val), (x_te, y_te)

def construir_cnn(n_classes, lr, dropout, neuronios_dense, nome="CNN_Otimizada"):
    m = keras.Sequential(name=nome)
    m.add(layers.Input(TAMANHO_IMG + (3,)))
    m.add(layers.RandomFlip("horizontal"))
    m.add(layers.RandomRotation(0.05))
    m.add(layers.RandomZoom(0.1))
    m.add(layers.Rescaling(1.0 / 255))

    for f in [32, 64, 128, 256]:
        m.add(layers.Conv2D(f, 3, padding="same", activation="relu"))
        m.add(layers.BatchNormalization())
        m.add(layers.MaxPooling2D())

    m.add(layers.GlobalAveragePooling2D())
    m.add(layers.Dense(int(neuronios_dense), activation="relu"))
    m.add(layers.Dropout(float(dropout)))
    m.add(layers.Dense(n_classes, activation="softmax"))

    m.compile(
        optimizer=keras.optimizers.Adam(learning_rate=float(lr)),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return m

LIMITES_INFERIORES = [-4.0, 0.10, 64.0]
LIMITES_SUPERIORES = [-2.3, 0.50, 256.0]


def decodificar_hiperparametros(x):
    lr = 10 ** float(x[0])
    dropout = float(x[1])
    neuronios = int(round(x[2]))
    return lr, dropout, neuronios

class FuncaoObjetivoEnxame:
    def __init__(self, n_classes, ds_tr_rapido, ds_val, pesos_classe, nome_algoritmo="Enxame"):
        self.n_classes = n_classes
        self.ds_tr = ds_tr_rapido  # funcao que cria o dataset (novo a cada avaliacao)
        self.ds_val = ds_val
        self.pesos_classe = pesos_classe
        self.nome_algoritmo = nome_algoritmo
        self.historico_avaliacoes = []
        self.n_avaliacoes = 0  # treinos reais (configuracoes novas)
        self.n_chamadas = 0    # chamadas feitas pela SwarmPackagePy (inclui repeticoes)
        # A SwarmPackagePy reavalia solucoes ja avaliadas (PSO: function(Pbest) e
        # function(Gbest) por iteracao; GWO: alpha, Gbest e mais n no fim).
        # A cache evita retreinar a mesma configuracao: elimina ruido nessas
        # comparacoes e garante o MESMO numero de treinos reais nos dois algoritmos.
        self.cache = {}

    def __call__(self, x):
        lr, dropout, neuronios = decodificar_hiperparametros(x)
        self.n_chamadas += 1
        chave = (round(float(x[0]), 4), round(dropout, 4), neuronios)
        if chave in self.cache:
            return self.cache[chave]
        self.n_avaliacoes += 1

        t0 = time.time()
        tf.keras.backend.clear_session()
        estado_np = np.random.get_state()  # guardar o gerador usado pelo enxame
        keras.utils.set_random_seed(SEED)  # mesma config -> mesmo resultado
        modelo = construir_cnn(self.n_classes, lr, dropout, neuronios)

        hist = modelo.fit(
            self.ds_tr(),  # dataset novo -> mesma ordem de baralhamento em todas as avaliacoes
            validation_data=self.ds_val,
            epochs=EPOCAS_AVALIACAO,
            class_weight=self.pesos_classe,
            verbose=0,
        )

        val_loss = float(min(hist.history["val_loss"]))
        tempo = time.time() - t0
        np.random.set_state(estado_np)  # repor: o enxame continua a sua sequencia aleatoria
        self.cache[chave] = val_loss

        self.historico_avaliacoes.append(
            {
                "avaliacao": self.n_avaliacoes,
                "algoritmo": self.nome_algoritmo,
                "lr": lr,
                "dropout": dropout,
                "neuronios": neuronios,
                "parametros": modelo.count_params(),
                "val_loss": val_loss,
                "tempo_seg": round(tempo, 1),
            }
        )

        print(
            f"  [{self.nome_algoritmo} #{self.n_avaliacoes:02d}] lr={lr:.5f}, "
            f"dropout={dropout:.2f}, dense={neuronios:3d} -> val_loss={val_loss:.4f} ({tempo:.1f}s)"
        )
        return val_loss

def avaliar_modelo(modelo, ds_teste, y_true, classes):
    probs = modelo.predict(ds_teste, verbose=0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    previsto = probs.argmax(axis=1)
    cm = confusion_matrix(y_true, previsto)

    especificidades = []
    n_classes = len(classes)
    for i in range(n_classes):
        tp = cm[i, i]
        fn = cm[i].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp
        especificidades.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)

    metricas = {
        "accuracy": float(accuracy_score(y_true, previsto)),
        "precision_macro": float(precision_score(y_true, previsto, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, previsto, average="macro", zero_division=0)),
        "especificidade_macro": float(np.mean(especificidades)),
        "f1_macro": float(f1_score(y_true, previsto, average="macro", zero_division=0)),
        "auc_macro_ovr": float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro")),
    }
    return metricas, cm, previsto


def guardar_curvas(hist, nome, pasta_curvas):
    pasta_curvas.mkdir(parents=True, exist_ok=True)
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
    pasta_matrizes.mkdir(parents=True, exist_ok=True)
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


def guardar_grafico_convergencia(historico_pso, historico_gwo, pasta_convergencia):
    pasta_convergencia.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))

    melhor_pso = np.minimum.accumulate([h["val_loss"] for h in historico_pso])
    melhor_gwo = np.minimum.accumulate([h["val_loss"] for h in historico_gwo])

    ax.plot(range(1, len(melhor_pso) + 1), melhor_pso, label="PSO (Particle Swarm Optimization)", marker="o")
    ax.plot(range(1, len(melhor_gwo) + 1), melhor_gwo, label="GWO (Grey Wolf Optimizer)", marker="s")
    ax.set_title("Convergencia da Otimizacao por Enxame (Meta II)")
    ax.set_xlabel("Treinos reais da funcao objetivo (configuracoes distintas)")
    ax.set_ylabel("Melhor val_loss acumulada")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig(pasta_convergencia / "Convergencia_PSO_vs_GWO.png", dpi=150)
    plt.close()


def treino_final(nome, n_classes, lr, dropout, neuronios, ds_tr, ds_val, ds_te, y_te, classes, pesos_classe):
    """Treino final com o MESMO protocolo para todos os modelos (referencia, PSO, GWO).
    Repete para cada seed de SEEDS_FINAL; graficos/modelo guardados da 1.a seed."""
    por_seed = []
    pred_1 = None
    for i, s in enumerate(SEEDS_FINAL):
        print(f"\n[{nome}] Treino final (seed={s}) lr={lr:.6f}, dropout={dropout:.2f}, dense={neuronios}")
        tf.keras.backend.clear_session()
        keras.utils.set_random_seed(s)
        t0 = time.time()
        modelo = construir_cnn(n_classes, lr, dropout, neuronios, nome=nome)
        hist = modelo.fit(
            ds_tr,
            validation_data=ds_val,
            epochs=EPOCAS_TREINO_FINAL,
            class_weight=pesos_classe,
            callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=PACIENCIA, restore_best_weights=True)],
            verbose=2,
        )
        tempo = time.time() - t0
        metricas, _, pred = avaliar_modelo(modelo, ds_te, y_te, classes)
        print(f"[{nome}] seed={s} -> {metricas}")
        por_seed.append(
            {
                "modelo": nome,
                "seed": s,
                "parametros": modelo.count_params(),
                "epocas": len(hist.history["loss"]),
                "tempo_treino_seg": round(tempo, 1),
                **metricas,
            }
        )
        if i == 0:
            pred_1 = pred
            guardar_curvas(hist, nome, PASTA_CURVAS)
            guardar_matrizes(nome, y_te, pred, classes, PASTA_MATRIZES)
            modelo.save(PASTA_MODELOS / f"{nome}.keras")

    df = pd.DataFrame(por_seed)
    resumo = {
        "parametros": int(df["parametros"].iloc[0]),
        "epocas": float(df["epocas"].mean()),
        "tempo_treino_seg": round(float(df["tempo_treino_seg"].mean()), 1),
    }
    for c in ["accuracy", "precision_macro", "recall_macro", "especificidade_macro", "f1_macro", "auc_macro_ovr"]:
        resumo[c] = float(df[c].mean())
    resumo["accuracy_std"] = float(df["accuracy"].std(ddof=0))
    resumo["f1_macro_std"] = float(df["f1_macro"].std(ddof=0))
    return resumo, por_seed, pred_1


def otimizar(nome_alg, algoritmo, n_classes, ds_tr_rapido, ds_val, pesos_classe):
    """Corre um algoritmo da SwarmPackagePy nas mesmas condicoes (mesma populacao inicial)."""
    print("\n" + "=" * 60)
    print(f" OTIMIZACAO COM {nome_alg} ({N_PARTICULAS} agentes, {N_ITERACOES} iteracoes)")
    print("=" * 60)
    func = FuncaoObjetivoEnxame(n_classes, ds_tr_rapido, ds_val, pesos_classe, nome_algoritmo=nome_alg)

    # Mesmo estado do gerador -> PSO e GWO partem exatamente da mesma populacao inicial
    np.random.seed(SEED)
    t0 = time.time()
    otimizador = algoritmo(
        n=N_PARTICULAS,
        function=func,
        lb=LIMITES_INFERIORES,
        ub=LIMITES_SUPERIORES,
        dimension=3,
        iteration=N_ITERACOES,
    )
    tempo = time.time() - t0

    melhor_x = otimizador.get_Gbest()
    melhor = decodificar_hiperparametros(melhor_x)
    melhor_val_loss = func(melhor_x)  # vem da cache (nao treina de novo)
    print(
        f"\n[{nome_alg} Concluido] Melhor solucao: lr={melhor[0]:.6f}, dropout={melhor[1]:.2f}, "
        f"dense={melhor[2]} | val_loss={melhor_val_loss:.4f} | treinos reais={func.n_avaliacoes}, "
        f"chamadas={func.n_chamadas} | {tempo/60:.1f} min"
    )
    return func, melhor, melhor_val_loss, tempo


def main():
    for pasta in [PASTA_SAIDA, PASTA_CURVAS, PASTA_MATRIZES, PASTA_RELATORIOS, PASTA_MODELOS, PASTA_CONVERGENCIA]:
        pasta.mkdir(parents=True, exist_ok=True)

    keras.utils.set_random_seed(SEED)
    classes, caminhos, rotulos = listar_imagens(PASTA_DADOS)
    n_classes = len(classes)
    print(f"Dataset: {len(caminhos)} imagens, {n_classes} classes: {classes}")

    (x_tr, y_tr), (x_val, y_val), (x_te, y_te) = preparar_splits(caminhos, rotulos)
    print(f"Divisao: Treino={len(x_tr)}, Validacao={len(x_val)}, Teste={len(x_te)}")

    pesos = compute_class_weight("balanced", classes=np.arange(n_classes), y=y_tr)
    pesos_classe = {i: float(pesos[i]) for i in range(n_classes)}

    # Datasets
    ds_treino_completo = criar_dataset(x_tr, y_tr, treino=True)
    ds_treino_rapido = lambda: criar_dataset(x_tr, y_tr, treino=True, fracao=FRACAO_DADOS_OTIM)
    ds_val = criar_dataset(x_val, y_val, treino=False)
    ds_teste = criar_dataset(x_te, y_te, treino=False)

    resultados_comparativos = []
    resultados_por_seed = []
    previsoes = {}

    print("\n" + "=" * 60)
    print(" 1. MODELO DE REFERENCIA (CNN_B_cw da Meta I, antes da otimizacao)")
    print("=" * 60)

    # Referencia retreinada com o MESMO protocolo dos modelos otimizados (comparacao justa)
    LR_REF, DP_REF, NEU_REF = 5e-4, 0.40, 128
    resumo, por_seed, pred = treino_final(
        "CNN_Referencia", n_classes, LR_REF, DP_REF, NEU_REF,
        ds_treino_completo, ds_val, ds_teste, y_te, classes, pesos_classe,
    )
    resultados_por_seed += por_seed
    previsoes["Referencia"] = pred
    resultados_comparativos.append(
        {
            "modelo": "CNN_Referencia",
            "algoritmo": "Nenhum (Baseline)",
            "lr": LR_REF,
            "dropout": DP_REF,
            "neuronios_dense": NEU_REF,
            "melhor_val_loss_otim": np.nan,
            "treinos_otimizacao": 0,
            "chamadas_funcao_objetivo": 0,
            "tempo_otimizacao_seg": 0.0,
            **resumo,
        }
    )

    # Informativo: modelo original gravado na Meta I (treinado com 40 epocas / paciencia 8)
    if PASTA_REF_META1.exists():
        print(f"\nA avaliar tambem o modelo gravado da Meta I: {PASTA_REF_META1}")
        modelo_m1 = keras.models.load_model(PASTA_REF_META1)
        metricas_m1, _, _ = avaliar_modelo(modelo_m1, ds_teste, y_te, classes)
        resultados_comparativos.append(
            {
                "modelo": "CNN_B_cw (Meta I gravado, 40 ep.)",
                "algoritmo": "Nenhum (informativo)",
                "lr": LR_REF,
                "dropout": DP_REF,
                "neuronios_dense": NEU_REF,
                "parametros": modelo_m1.count_params(),
                **metricas_m1,
            }
        )

    historicos = {}
    for nome_alg, algoritmo in [("PSO", pso), ("GWO", gwo)]:
        func, (lr, dp, neu), melhor_val_loss, tempo_otim = otimizar(
            nome_alg, algoritmo, n_classes, ds_treino_rapido, ds_val, pesos_classe
        )
        historicos[nome_alg] = func.historico_avaliacoes

        nome_modelo = f"CNN_Otimizada_{nome_alg}"
        resumo, por_seed, pred = treino_final(
            nome_modelo, n_classes, lr, dp, neu,
            ds_treino_completo, ds_val, ds_teste, y_te, classes, pesos_classe,
        )
        resultados_por_seed += por_seed
        previsoes[nome_alg] = pred
        resultados_comparativos.append(
            {
                "modelo": nome_modelo,
                "algoritmo": nome_alg,
                "lr": round(lr, 6),
                "dropout": round(dp, 3),
                "neuronios_dense": neu,
                "melhor_val_loss_otim": melhor_val_loss,
                "treinos_otimizacao": func.n_avaliacoes,
                "chamadas_funcao_objetivo": func.n_chamadas,
                "tempo_otimizacao_seg": round(tempo_otim, 1),
                **resumo,
            }
        )
        # guardar logo (nao perder resultados se o script for interrompido)
        pd.DataFrame(func.historico_avaliacoes).round(6).to_csv(
            PASTA_RELATORIOS / f"Historico_Avaliacoes_{nome_alg}.csv", index=False
        )
        pd.DataFrame(resultados_comparativos).round(4).to_csv(
            PASTA_RELATORIOS / "Resultados_Comparativos_Meta2.csv", index=False
        )

    # Results
    guardar_grafico_convergencia(historicos["PSO"], historicos["GWO"], PASTA_CONVERGENCIA)

    df_res = pd.DataFrame(resultados_comparativos).round(4)
    df_res.to_csv(PASTA_RELATORIOS / "Resultados_Comparativos_Meta2.csv", index=False)
    pd.DataFrame(resultados_por_seed).round(4).to_csv(
        PASTA_RELATORIOS / "Resultados_Por_Seed_Meta2.csv", index=False
    )

    print("\n" + "=" * 60)
    print(" TABELA COMPARATIVA FINAL (META II)")
    print("=" * 60)
    print(df_res.to_string(index=False))

    # Relatorios
    for nome_m, pred_m in previsoes.items():
        rep = classification_report(y_te, pred_m, target_names=classes, digits=3, zero_division=0)
        (PASTA_RELATORIOS / f"Relatorio_Classificacao_{nome_m}.txt").write_text(rep, encoding="utf-8")


if __name__ == "__main__":
    main()
