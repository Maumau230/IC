"""
RoadSafe - Meta 3 (IC 26-27): Transfer learning, otimizacao das camadas de topo e deployment.

Fluxo (cada passo corresponde a um ponto do enunciado):
  1. Qualidade e distribuicao dos dados; divisao 70/15/15 estratificada (random_state=42, igual as Metas 1 e 2).
  2. Base pre-treinada CONGELADA (MobileNetV2 ou EfficientNetB0) -> features extraidas UMA vez e guardadas em cache.
     O balanceamento por oversampling usa versoes aumentadas (augmentation) das imagens de treino.
  3. Otimizacao SO das camadas de topo (6 hiper-parametros) com PSO, GWO (SwarmPackagePy),
     Random Search e Grid Search; todos registados para o Excel (analise de sensibilidade).
  4. Impacto do tamanho do treino (25/50/75/100%) e do tipo de balanceamento, com varias sementes.
  5. Modelo final escolhido pela VALIDACAO; (opcional) fine-tuning controlado das ultimas camadas.
  6. Persistencia: modelo de ponta a ponta (a imagem RGB 0-255 entra no modelo; o pre-processamento vai
     la dentro) + classes.json. Avaliacao final no TESTE com o modelo recarregado do disco.

O conjunto de teste NAO e usado para escolher hiper-parametros, fracao, semente nem modelo.
Os valores de teste que aparecem nas tabelas de fracoes/ablacao servem apenas para analise.

Instalacao (se o SwarmPackagePy falhar a instalar):
    pip install --no-build-isolation SwarmPackagePy
    pip install tensorflow scikit-learn pandas matplotlib openpyxl pillow

Correr na pasta onde esta a pasta "Road Issues":
    python RoadSafe_Meta3.py
    python RoadSafe_Meta3.py --finetune          (fine-tuning opcional, mais lento)
    python RoadSafe_Meta3.py --backbone EfficientNetB0
"""
import argparse
import contextlib
import hashlib
import json
import shutil
import textwrap
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from tensorflow import keras
from tensorflow.keras import layers

from SwarmPackagePy import gwo, pso

SEED = 42
TIPOS_IMG = {".jpg", ".jpeg", ".png"}

# ---------- Espaco de pesquisa (so camadas de topo) ----------
# O enxame trabalha em [0,1]^6 e `descodificar` converte para valores reais/discretos.
DIM = 6
LR_LOG = (-4.0, -2.0)            # learning rate: 1e-4 .. 1e-2 (escala log, passo 0.1)
DROPOUT = (0.1, 0.6)             # passo 0.05
UNIDADES = [64, 128, 256, 512]
BATCHES = [16, 32, 64, 128]
L2_LOG = (-6.0, -2.0)            # regularizacao L2: 1e-6 .. 1e-2 (escala log, passo 0.5)
ATIVACOES = ["relu", "elu", "swish"]
NOMES_HP = ["lr", "dropout", "unidades", "batch", "l2", "ativacao"]

# Grid Search (grelha grosseira; os restantes hiper-parametros ficam fixos)
GRELHA = {"lr": [3e-4, 1e-3, 3e-3], "unidades": [128, 256, 512], "dropout": [0.3, 0.5], "batch": [32, 64]}
GRELHA_FIXOS = {"l2": 1e-4, "ativacao": "relu"}


# ======================================================================================
# Utilitarios
# ======================================================================================
def ler_args():
    p = argparse.ArgumentParser(description="RoadSafe Meta 3")
    p.add_argument("--data-dir", default="Road Issues",
                   help="pasta com uma subpasta por classe (o split 70/15/15 e feito pelo script)")
    p.add_argument("--splits-dir", default=None,
                   help="pasta com train/val/test (cada uma com subpastas por classe): usa o split JA existente "
                        "das Metas 1/2 em vez de o refazer (ignora --data-dir)")
    p.add_argument("--split-agrupado", action="store_true",
                   help="REFAZ o split 70/15/15 agrupando as versoes da mesma foto (nome antes de '.rf.', dataset do "
                        "Roboflow) para que NUNCA fiquem repartidas por treino/validacao/teste. Junta as imagens de "
                        "--splits-dir (ou --data-dir) e ignora a divisao que la estiver")
    p.add_argument("--exportar-split", default=None,
                   help="copia as imagens do split usado para <pasta>/train|val|test/<classe>/ (para treinar a CNN "
                        "da Meta 1 exatamente no mesmo split)")
    p.add_argument("--out", default="Resultados_Meta3")
    p.add_argument("--modelo-dir", default="modelo", help="pasta com os artefactos para a app")
    p.add_argument("--backbone", default="MobileNetV2", choices=["MobileNetV2", "EfficientNetB0"])
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--pesos", default="imagenet", choices=["imagenet", "none"])
    p.add_argument("--batch-extracao", type=int, default=64)
    p.add_argument("--balanceamento", default="oversample", choices=["oversample", "undersample", "none"])
    p.add_argument("--n-agentes", type=int, default=8)
    p.add_argument("--n-iter", type=int, default=6)
    p.add_argument("--fracoes", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0])
    p.add_argument("--seeds-final", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--epocas-opt", type=int, default=30)
    p.add_argument("--epocas-final", type=int, default=60)
    p.add_argument("--finetune", action="store_true", help="fine-tuning controlado das ultimas camadas")
    p.add_argument("--ft-camadas", type=int, default=30)
    p.add_argument("--ft-epocas", type=int, default=4)
    p.add_argument("--ft-batch", type=int, default=32)
    p.add_argument("--refazer-cache", action="store_true")
    return p.parse_args()


@contextlib.contextmanager
def preservar_rng_numpy():
    """
    O SwarmPackagePy usa o gerador GLOBAL do numpy. keras.utils.set_random_seed() repoe esse gerador,
    o que faria o PSO/GWO repetir os mesmos coeficientes aleatorios em todas as iteracoes.
    Por isso guardamos e restauramos o estado do numpy a volta de cada treino.
    """
    estado = np.random.get_state()
    try:
        yield
    finally:
        np.random.set_state(estado)


def curtos(classes):
    return [c.replace(" Issues", "").replace(" issues", "") for c in classes]


# ======================================================================================
# 1. Dados: listagem, qualidade, divisao
# ======================================================================================
def listar_imagens(pasta):
    """Mesma listagem das Metas 1 e 2 (garante a mesma divisao treino/validacao/teste)."""
    pasta = Path(pasta)
    classes = sorted(d.name for d in pasta.iterdir() if d.is_dir())
    caminhos, rotulos = [], []
    for i, nome in enumerate(classes):
        for f in (pasta / nome).rglob("*"):
            if f.suffix.lower() in TIPOS_IMG:
                caminhos.append(str(f))
                rotulos.append(i)
    return classes, np.array(caminhos), np.array(rotulos)


def listar_splits(pasta):
    """
    Le um split JA feito: <pasta>/train, <pasta>/val, <pasta>/test, cada um com subpastas por classe.
    Devolve classes, caminhos, rotulos e os indices (treino, validacao, teste) sobre `caminhos`.
    """
    pasta = Path(pasta)
    nomes_possiveis = {"train": ("train",), "val": ("val", "validation", "valid"), "test": ("test",)}
    dirs = {}
    for parte, alternativas in nomes_possiveis.items():
        d = next((pasta / n for n in alternativas if (pasta / n).is_dir()), None)
        if d is None:
            raise SystemExit(f"Nao encontrei a pasta '{alternativas[0]}' dentro de {pasta}")
        dirs[parte] = d
    classes_por_parte = {k: sorted(p.name for p in d.iterdir() if p.is_dir()) for k, d in dirs.items()}
    for k, c in classes_por_parte.items():
        if not c:
            raise SystemExit(f"{dirs[k]} nao tem subpastas por classe (esperava uma pasta por classe). "
                             f"Usa --data-dir com a pasta das imagens originais.")
    if not (classes_por_parte["train"] == classes_por_parte["val"] == classes_por_parte["test"]):
        raise SystemExit(f"As classes de train/val/test nao coincidem: {classes_por_parte}")
    classes = classes_por_parte["train"]
    caminhos, rotulos, idx = [], [], {"train": [], "val": [], "test": []}
    for parte in ("train", "val", "test"):
        for i, c in enumerate(classes):
            for f in sorted((dirs[parte] / c).rglob("*")):
                if f.suffix.lower() in TIPOS_IMG:
                    idx[parte].append(len(caminhos))
                    caminhos.append(str(f))
                    rotulos.append(i)
    return (classes, np.array(caminhos), np.array(rotulos),
            np.array(idx["train"]), np.array(idx["val"]), np.array(idx["test"]))


def nome_base(caminho):
    """Nome da foto ORIGINAL: o Roboflow acrescenta '.rf.<hash>' a cada versao aumentada da mesma foto."""
    return Path(caminho).name.split(".rf.")[0]


def grupos_de(caminhos, rotulos):
    """Chave de grupo = classe + nome-base (versoes da mesma foto ficam no mesmo grupo)."""
    return np.array([f"{r}|{nome_base(p)}" for p, r in zip(caminhos, rotulos)])


def analisar_qualidade(caminhos, rotulos, classes):
    """Verifica ficheiros corrompidos, dimensoes, modos de cor e duplicados exatos (MD5)."""
    reg, corrompidas = [], []
    for i, p in enumerate(caminhos):
        try:
            with Image.open(p) as im:
                w, h = im.size
                modo = im.mode
                im.verify()
            md5 = hashlib.md5(Path(p).read_bytes()).hexdigest()
            reg.append({"idx": i, "classe": classes[rotulos[i]], "largura": w, "altura": h,
                        "modo": modo, "kb": Path(p).stat().st_size / 1024, "md5": md5,
                        "grupo": f"{rotulos[i]}|{nome_base(p)}"})
        except Exception as e:  # noqa: BLE001
            corrompidas.append((p, str(e)[:80]))
    return pd.DataFrame(reg), corrompidas


def resumo_qualidade(df, corrompidas, i_tr, i_val, i_te):
    md5_tr, md5_val = set(df.loc[df.idx.isin(i_tr), "md5"]), set(df.loc[df.idx.isin(i_val), "md5"])
    g_tr, g_val = set(df.loc[df.idx.isin(i_tr), "grupo"]), set(df.loc[df.idx.isin(i_val), "grupo"])
    te = df[df.idx.isin(i_te)]
    val = df[df.idx.isin(i_val)]
    grupos = df.groupby("md5").size()
    lado_min = np.minimum(df.largura, df.altura)
    linhas = [
        ("Imagens analisadas", len(df)),
        ("Ficheiros corrompidos/ilegiveis", len(corrompidas)),
        ("Largura min / mediana / max (px)", f"{df.largura.min()} / {int(df.largura.median())} / {df.largura.max()}"),
        ("Altura min / mediana / max (px)", f"{df.altura.min()} / {int(df.altura.median())} / {df.altura.max()}"),
        ("Imagens com lado menor < 64 px", int((lado_min < 64).sum())),
        ("Modos de cor", ", ".join(f"{k}: {v}" for k, v in df.modo.value_counts().items())),
        ("Grupos de duplicados exatos (MD5)", int((grupos > 1).sum())),
        ("Imagens de VALIDACAO com duplicado exato no treino", int(val.md5.isin(md5_tr).sum())),
        ("Imagens de TESTE com duplicado exato no treino", int(te.md5.isin(md5_tr).sum())),
        ("Imagens de TESTE com duplicado exato na validacao", int(te.md5.isin(md5_val).sum())),
        ("Fotos originais distintas (nome-base, por classe)", int(df.grupo.nunique())),
        ("Imagens de VALIDACAO com versao da mesma foto no treino (fuga)",
         f"{int(val.grupo.isin(g_tr).sum())} ({100 * val.grupo.isin(g_tr).mean():.1f}%)"),
        ("Imagens de TESTE com versao da mesma foto no treino (fuga)",
         f"{int(te.grupo.isin(g_tr).sum())} ({100 * te.grupo.isin(g_tr).mean():.1f}%)"),
        ("Imagens de TESTE com versao da mesma foto na validacao (fuga)",
         f"{int(te.grupo.isin(g_val).sum())} ({100 * te.grupo.isin(g_val).mean():.1f}%)"),
    ]
    return pd.DataFrame(linhas, columns=["Verificacao", "Resultado"])


def dividir(rotulos):
    """70/15/15 estratificado, random_state=42 (igual as Metas 1 e 2; feito sobre indices)."""
    idx = np.arange(len(rotulos))
    i_tr, i_rest = train_test_split(idx, test_size=0.30, stratify=rotulos, random_state=SEED)
    i_val, i_te = train_test_split(i_rest, test_size=0.50, stratify=rotulos[i_rest], random_state=SEED)
    return np.sort(i_tr), np.sort(i_val), np.sort(i_te)


def dividir_agrupado(rotulos, grupos, n_blocos=20):
    """
    70/15/15 estratificado POR CLASSE e AGRUPADO por foto original: todas as versoes de uma foto vao para o mesmo
    conjunto. Usa StratifiedGroupKFold com 20 blocos (~5% cada): 14 -> treino, 3 -> validacao, 3 -> teste.
    """
    sgkf = StratifiedGroupKFold(n_splits=n_blocos, shuffle=True, random_state=SEED)
    bloco = -np.ones(len(rotulos), dtype=int)
    for b, (_, i_b) in enumerate(sgkf.split(np.zeros(len(rotulos)), rotulos, grupos)):
        bloco[i_b] = b
    ordem = np.random.default_rng(SEED).permutation(n_blocos)
    i_te = np.where(np.isin(bloco, ordem[:3]))[0]
    i_val = np.where(np.isin(bloco, ordem[3:6]))[0]
    i_tr = np.where(np.isin(bloco, ordem[6:]))[0]
    g = [set(grupos[i]) for i in (i_tr, i_val, i_te)]
    assert not (g[0] & g[1] or g[0] & g[2] or g[1] & g[2]), "ERRO: ha fotos repartidas por varios conjuntos"
    return i_tr, i_val, i_te


def exportar_split(caminhos, y, classes, i_tr, i_val, i_te, pasta, relatorios):
    """Guarda o split usado (CSV) e, se pedido, copia as imagens para <pasta>/train|val|test/<classe>/."""
    linhas = []
    for nome, idx in (("train", i_tr), ("val", i_val), ("test", i_te)):
        for i in idx:
            linhas.append({"split": nome, "classe": classes[y[i]], "grupo": nome_base(caminhos[i]),
                           "ficheiro": Path(caminhos[i]).name, "caminho_origem": caminhos[i]})
    pd.DataFrame(linhas).to_csv(Path(relatorios) / "split_usado.csv", index=False, encoding="utf-8-sig")
    if pasta:
        for nome, idx in (("train", i_tr), ("val", i_val), ("test", i_te)):
            for i in idx:
                dest = Path(pasta) / nome / classes[y[i]]
                dest.mkdir(parents=True, exist_ok=True)
                shutil.copy2(caminhos[i], dest / Path(caminhos[i]).name)
        print(f"Split copiado para {pasta} (train/val/test)")


def subconjunto(i_tr, y, frac):
    """Subconjunto ESTRATIFICADO e ANINHADO do treino (25% esta contido em 50%, etc.)."""
    if frac >= 1.0:
        return i_tr
    rng = np.random.default_rng(SEED)
    partes = []
    for c in np.unique(y[i_tr]):
        idc = rng.permutation(i_tr[y[i_tr] == c])
        partes.append(idc[: max(1, int(round(frac * len(idc))))])
    return np.sort(np.concatenate(partes))


# ======================================================================================
# 2. Base pre-treinada, augmentation, features em cache
# ======================================================================================
def criar_base(nome, img, pesos):
    kw = dict(include_top=False, weights=None if pesos == "none" else "imagenet",
              input_shape=(img, img, 3), pooling="avg")
    if nome == "MobileNetV2":
        base = keras.applications.MobileNetV2(**kw)
        pre = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="preprocessamento")   # [0,255] -> [-1,1]
    else:
        base = keras.applications.EfficientNetB0(**kw)       # ja inclui o seu pre-processamento (espera 0-255)
        pre = layers.Rescaling(1.0, name="preprocessamento")
    base.trainable = False
    return base, pre


def criar_extrator(base, pre, img):
    inp = keras.Input((img, img, 3))
    return keras.Model(inp, base(pre(inp), training=False), name="extrator")


def criar_augmentation(seed):
    return keras.Sequential([
        layers.RandomFlip("horizontal", seed=seed),
        layers.RandomRotation(0.08, seed=seed),
        layers.RandomZoom(0.15, seed=seed),
        layers.RandomBrightness(0.2, value_range=(0, 255), seed=seed),
        layers.RandomContrast(0.2, seed=seed),
    ], name="augmentation")


def ler_imagem(caminho, img):
    x = tf.image.decode_image(tf.io.read_file(caminho), channels=3, expand_animations=False)
    x.set_shape([None, None, 3])
    return tf.image.resize(x, (img, img))          # float32 em [0, 255]; a app usa EXATAMENTE a mesma funcao


def ds_imagens(caminhos, img, batch, aug=None):
    ds = tf.data.Dataset.from_tensor_slices(np.asarray(caminhos))
    ds = ds.map(lambda p: ler_imagem(p, img), num_parallel_calls=tf.data.AUTOTUNE, deterministic=True).batch(batch)
    if aug is not None:
        ds = ds.map(lambda x: aug(x, training=True), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def ds_com_rotulos(caminhos, rotulos, img, batch, treino=False, seed=SEED):
    ds = tf.data.Dataset.from_tensor_slices((np.asarray(caminhos), np.asarray(rotulos)))
    if treino:
        ds = ds.shuffle(len(caminhos), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(lambda p, l: (ler_imagem(p, img), l), num_parallel_calls=tf.data.AUTOTUNE,
                deterministic=not treino).batch(batch)
    if treino:
        aug = criar_augmentation(seed)
        ds = ds.map(lambda x, l: (aug(x, training=True), l), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def extrair(extrator, caminhos, img, batch, aug=None, rotulo=""):
    t = time.time()
    f = extrator.predict(ds_imagens(caminhos, img, batch, aug), verbose=1)
    print(f"  {rotulo}: {len(caminhos)} imagens em {time.time() - t:.0f}s")
    return f.astype("float32")


def obter_features(a, extrator, caminhos, i_tr, cache):
    """Features originais de TODAS as imagens + 1 versao aumentada de cada imagem de TREINO."""
    if cache.exists() and not a.refazer_cache:
        z = np.load(cache, allow_pickle=False)
        if np.array_equal(z["paths"], caminhos) and np.array_equal(z["aug_idx"], i_tr):
            print(f"Cache de features encontrada ({cache}); a reutilizar.")
            return z["feats"], z["feats_aug"]
        print("Cache existente nao corresponde aos dados atuais; a recalcular.")
    print("A extrair features (so acontece uma vez; fica em cache)...")
    feats = extrair(extrator, caminhos, a.img_size, a.batch_extracao, rotulo="originais")
    feats_aug = np.zeros_like(feats)
    feats_aug[i_tr] = extrair(extrator, caminhos[i_tr], a.img_size, a.batch_extracao,
                              aug=criar_augmentation(SEED), rotulo="aumentadas (treino)")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, paths=caminhos, aug_idx=i_tr, feats=feats, feats_aug=feats_aug)
    return feats, feats_aug


def balancear(idx_sub, y, feats, feats_aug, estrategia, seed):
    """
    Balanceia APENAS o treino.
      oversample : completa cada classe ate ao tamanho da maior, usando versoes aumentadas das suas imagens
                   (se faltarem, volta a amostrar com reposicao do conjunto original+aumentado).
      undersample: reduz cada classe ao tamanho da mais pequena (amostragem aleatoria sem reposicao).
      none       : usa o treino tal como esta.
    """
    rng = np.random.default_rng(seed)
    K = int(y.max()) + 1
    cont = np.bincount(y[idx_sub], minlength=K)
    alvo = cont.max() if estrategia == "oversample" else cont[cont > 0].min()
    Xs, ys = [], []
    for c in range(K):
        idc = idx_sub[y[idx_sub] == c]
        if estrategia == "none":
            Xc = feats[idc]
        elif estrategia == "undersample":
            Xc = feats[rng.choice(idc, size=alvo, replace=False)]
        else:
            Xc = feats[idc]
            falta = alvo - len(idc)
            if falta > 0:
                aug = feats_aug[idc]
                if falta <= len(idc):
                    extra = aug[rng.choice(len(idc), size=falta, replace=False)]
                else:
                    pool = np.concatenate([feats[idc], aug])
                    extra = np.concatenate([aug, pool[rng.integers(0, len(pool), falta - len(idc))]])
                Xc = np.concatenate([Xc, extra])
        Xs.append(Xc)
        ys.append(np.full(len(Xc), c))
    X, yb = np.concatenate(Xs), np.concatenate(ys)
    p = rng.permutation(len(X))
    return X[p], yb[p]


# ======================================================================================
# 3. Camadas de topo, metricas e funcao objetivo
# ======================================================================================
def construir_cabeca(dim, n_classes, hp):
    m = keras.Sequential([
        keras.Input(shape=(dim,)),
        layers.Dense(hp["unidades"], activation=hp["ativacao"],
                     kernel_regularizer=keras.regularizers.l2(hp["l2"])),
        layers.Dropout(hp["dropout"]),
        layers.Dense(n_classes, activation="softmax"),
    ], name="cabeca")
    m.compile(optimizer=keras.optimizers.Adam(hp["lr"]),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


def treinar_cabeca(X, y, Xv, yv, hp, n_classes, seed, epocas, paciencia, verbose=0):
    with preservar_rng_numpy():
        keras.utils.set_random_seed(seed)
        m = construir_cabeca(X.shape[1], n_classes, hp)
        h = m.fit(X, y, validation_data=(Xv, yv), epochs=epocas, batch_size=int(hp["batch"]),
                  callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=paciencia,
                                                           restore_best_weights=True)],
                  verbose=verbose)
    return m, h.history


def calcular_metricas(y, probs, n_classes):
    probs = probs / probs.sum(axis=1, keepdims=True)
    prev = probs.argmax(axis=1)
    cm = confusion_matrix(y, prev, labels=np.arange(n_classes))
    esp = []
    for i in range(n_classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i].sum() - tp
        tn = cm.sum() - tp - fp - fn
        esp.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)
    try:
        auc = float(roc_auc_score(y, probs, multi_class="ovr", average="macro", labels=np.arange(n_classes)))
    except ValueError:
        auc = float("nan")
    return {
        "accuracy": float(accuracy_score(y, prev)),
        "precision_macro": float(precision_score(y, prev, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y, prev, average="macro", zero_division=0)),
        "especificidade_macro": float(np.mean(esp)),
        "f1_macro": float(f1_score(y, prev, average="macro", zero_division=0)),
        "auc_macro_ovr": auc,
    }


def _escolher(lista, u):
    return lista[min(int(u * len(lista)), len(lista) - 1)]


def descodificar(x):
    """Vetor em [0,1]^6 -> configuracao concreta (discretizada, para a cache funcionar)."""
    x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
    lr_log = round(round((LR_LOG[0] + x[0] * (LR_LOG[1] - LR_LOG[0])) / 0.1) * 0.1, 2)
    drop = round(round((DROPOUT[0] + x[1] * (DROPOUT[1] - DROPOUT[0])) / 0.05) * 0.05, 2)
    l2_log = round(round((L2_LOG[0] + x[4] * (L2_LOG[1] - L2_LOG[0])) / 0.5) * 0.5, 2)
    return {"lr": float(10 ** lr_log), "dropout": float(drop), "unidades": int(_escolher(UNIDADES, x[2])),
            "batch": int(_escolher(BATCHES, x[3])), "l2": float(10 ** l2_log),
            "ativacao": _escolher(ATIVACOES, x[5])}


def chave(hp):
    return (round(float(np.log10(hp["lr"])), 2), round(float(hp["dropout"]), 2), int(hp["unidades"]),
            int(hp["batch"]), round(float(np.log10(hp["l2"])), 2), hp["ativacao"])


class Objetivo:
    """
    Funcao objetivo: configuracao -> treina a cabeca -> F1-macro na VALIDACAO -> devolve 1 - F1 (a biblioteca minimiza).
    Orcamento: no maximo `orcamento` treinos DISTINTOS; configuracoes repetidas vem de cache (nao contam).
    """

    def __init__(self, nome, dados, orcamento, epocas, paciencia=4, pasta_cache=None):
        self.nome, self.orcamento, self.epocas, self.paciencia = nome, orcamento, epocas, paciencia
        self.Xtr, self.ytr, self.Xv, self.yv, self.K = dados
        self.cache, self.historico = {}, []
        self.chamadas = self.cortadas = 0
        self.melhor = 1.0
        # RETOMA: cada treino concluido e gravado em disco; se o script for interrompido e relancado com os
        # mesmos dados/parametros, as configuracoes ja treinadas sao lidas do ficheiro em vez de retreinadas.
        self.ficheiro = Path(pasta_cache) / f"opt_{nome}.json" if pasta_cache else None
        self.impressao = {"n_treino": int(len(self.Xtr)), "n_val": int(len(self.Xv)), "K": int(self.K),
                          "epocas": int(epocas), "paciencia": int(paciencia), "seed": SEED}
        self.disco = {}
        if self.ficheiro is not None and self.ficheiro.exists():
            try:
                z = json.loads(self.ficheiro.read_text(encoding="utf-8"))
                if z.get("impressao") == self.impressao:
                    self.disco = {chave(l): l for l in z["linhas"]}
                    print(f"[{nome}] retoma: {len(self.disco)} treinos ja feitos lidos de {self.ficheiro.name}")
            except Exception:  # noqa: BLE001
                self.disco = {}
        self.novas = list(self.disco.values())

    def _gravar(self):
        if self.ficheiro is not None:
            tmp = self.ficheiro.with_suffix(".tmp")
            tmp.write_text(json.dumps({"impressao": self.impressao, "linhas": self.novas}), encoding="utf-8")
            tmp.replace(self.ficheiro)

    def avaliar(self, hp):
        self.chamadas += 1
        k = chave(hp)
        if k in self.cache:
            return self.cache[k]
        if len(self.historico) >= self.orcamento:
            self.cortadas += 1
            return 1.0
        if k in self.disco:                       # ja treinado numa execucao anterior: ler, nao retreinar
            l = self.disco[k]
            self.cache[k] = 1.0 - l["f1_val"]
            self.melhor = min(self.melhor, self.cache[k])
            self.historico.append({**l, "avaliacao": len(self.historico) + 1,
                                   "melhor_f1_val": round(1.0 - self.melhor, 4)})
            print(f"[{self.nome}] {len(self.historico):02d}/{self.orcamento} (retomado) -> F1_val={l['f1_val']:.4f} "
                  f"(melhor {1 - self.melhor:.4f})")
            return self.cache[k]
        t = time.time()
        m, h = treinar_cabeca(self.Xtr, self.ytr, self.Xv, self.yv, hp, self.K, SEED, self.epocas, self.paciencia)
        prev = m.predict(self.Xv, batch_size=1024, verbose=0).argmax(axis=1)
        f1 = float(f1_score(self.yv, prev, average="macro", zero_division=0))
        custo = 1.0 - f1
        self.cache[k] = custo
        self.melhor = min(self.melhor, custo)
        self.historico.append({"metodo": self.nome, "avaliacao": len(self.historico) + 1, **hp,
                               "f1_val": round(f1, 4), "acc_val": round(float(accuracy_score(self.yv, prev)), 4),
                               "melhor_f1_val": round(1.0 - self.melhor, 4), "epocas": len(h["loss"]),
                               "tempo_s": round(time.time() - t, 2)})
        print(f"[{self.nome}] {len(self.historico):02d}/{self.orcamento} lr={hp['lr']:.1e} drop={hp['dropout']} "
              f"un={hp['unidades']} bs={hp['batch']} l2={hp['l2']:.0e} {hp['ativacao']} -> "
              f"F1_val={f1:.4f} (melhor {1 - self.melhor:.4f})")
        self.novas.append(dict(self.historico[-1]))
        self._gravar()
        return custo

    def __call__(self, x):
        return self.avaliar(descodificar(x))


def correr_swarm(nome, construtor, dados, orcamento, a):
    obj = Objetivo(nome, dados, orcamento, a.epocas_opt, pasta_cache=a.pasta_cache)
    np.random.seed(SEED)                      # semente do enxame (o treino preserva este estado)
    t0 = time.time()
    construtor(obj)
    return obj, time.time() - t0


def correr_random(dados, orcamento, a):
    obj = Objetivo("Random", dados, orcamento, a.epocas_opt, pasta_cache=a.pasta_cache)
    rng = np.random.default_rng(SEED)
    t0, tentativas = time.time(), 0
    while len(obj.historico) < orcamento and tentativas < orcamento * 50:
        obj(rng.random(DIM))
        tentativas += 1
    return obj, time.time() - t0


def correr_grid(dados, a):
    configs = [{**GRELHA_FIXOS, "lr": lr, "unidades": u, "dropout": d, "batch": b}
               for lr in GRELHA["lr"] for u in GRELHA["unidades"] for d in GRELHA["dropout"] for b in GRELHA["batch"]]
    obj = Objetivo("Grid", dados, len(configs), a.epocas_opt, pasta_cache=a.pasta_cache)
    t0 = time.time()
    for hp in configs:
        obj.avaliar(hp)
    return obj, time.time() - t0


# ======================================================================================
# 4. Modelo final: montagem, fine-tuning opcional, persistencia
# ======================================================================================
def montar_modelo(base, pre, cabeca, img):
    inp = keras.Input((img, img, 3), name="imagem_rgb_0_255")
    return keras.Model(inp, cabeca(base(pre(inp), training=False)), name="roadsafe_transfer")


def prever_imagens(modelo, caminhos, img, batch=32):
    return modelo.predict(ds_imagens(caminhos, img, batch), verbose=0)


def caminhos_balanceados(idx, caminhos, y, seed):
    rng = np.random.default_rng(seed)
    cont = np.bincount(y[idx])
    alvo, sel = cont.max(), []
    for c in range(len(cont)):
        idc = idx[y[idx] == c]
        sel.append(idc)
        if alvo > len(idc):
            sel.append(rng.choice(idc, size=alvo - len(idc), replace=True))
    sel = np.concatenate(sel)
    return caminhos[sel], y[sel]


def afinar(a, modelo, base, caminhos, y, i_tr, i_val):
    """Fine-tuning controlado: descongela as ultimas camadas (BatchNorm sempre congelada), lr muito baixo."""
    print(f"\n--- Fine-tuning das ultimas {a.ft_camadas} camadas da base ---")
    pv, yv = caminhos[i_val], y[i_val]
    base_val = f1_score(yv, prever_imagens(modelo, pv, a.img_size).argmax(1), average="macro", zero_division=0)
    pesos0 = modelo.get_weights()
    base.trainable = True
    for l in base.layers[:-a.ft_camadas]:
        l.trainable = False
    for l in base.layers:
        if isinstance(l, layers.BatchNormalization):
            l.trainable = False
    modelo.compile(optimizer=keras.optimizers.Adam(1e-5), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    cam_tr, y_tr = caminhos_balanceados(i_tr, caminhos, y, SEED)
    with preservar_rng_numpy():
        keras.utils.set_random_seed(SEED)
        modelo.fit(ds_com_rotulos(cam_tr, y_tr, a.img_size, a.ft_batch, treino=True),
                   validation_data=ds_com_rotulos(pv, yv, a.img_size, a.ft_batch),
                   epochs=a.ft_epocas, verbose=2,
                   callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=2,
                                                            restore_best_weights=True)])
    ft_val = f1_score(yv, prever_imagens(modelo, pv, a.img_size).argmax(1), average="macro", zero_division=0)
    print(f"F1-macro validacao: antes={base_val:.4f}  depois={ft_val:.4f}")
    if ft_val >= base_val + 0.003:
        print("Fine-tuning melhora a validacao -> mantido.")
        return True, base_val, ft_val
    modelo.set_weights(pesos0)
    print("Fine-tuning NAO melhora a validacao -> descartado (mantem-se so o treino do topo).")
    return False, base_val, ft_val


# ======================================================================================
# 5. Graficos e Excel
# ======================================================================================
def g_distribuicao(tabela, nomes, caminho):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(nomes))
    w = 0.38
    ax.bar(x - w / 2, tabela["Treino (original)"], w, label="Treino original")
    ax.bar(x + w / 2, tabela["Treino (balanceado)"], w, label="Treino balanceado")
    ax.set_xticks(x)
    ax.set_xticklabels(nomes, rotation=25, ha="right")
    ax.set_ylabel("Imagens")
    ax.set_title("Distribuicao das classes no treino")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(caminho, dpi=150)
    plt.close()


def g_convergencia(historicos, caminho):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for nome, h in historicos.items():
        ax.step([r["avaliacao"] for r in h], [r["melhor_f1_val"] for r in h], where="post", marker="o",
                ms=3, label=nome)
    ax.set_xlabel("Avaliacao da funcao objetivo (treinos distintos)")
    ax.set_ylabel("Melhor F1-macro na validacao")
    ax.set_title("Convergencia dos metodos de otimizacao")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig(caminho, dpi=150)
    plt.close()


def g_comparacao_metodos(df, caminho):
    metodos = list(df["metodo"].unique())
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.boxplot([df.loc[df.metodo == m, "f1_val"] for m in metodos])
    ax.set_xticks(range(1, len(metodos) + 1))
    ax.set_xticklabels(metodos)
    ax.set_ylabel("F1-macro na validacao")
    ax.set_title("Distribuicao dos F1 avaliados por metodo")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(caminho, dpi=150)
    plt.close()


def g_sensibilidade(df, caminho):
    cores = dict(zip(df["metodo"].unique(), plt.cm.tab10.colors))
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    for eixo, (col, esc) in zip(ax.ravel()[:3], [("lr", "log"), ("dropout", "linear"), ("l2", "log")]):
        for m, g in df.groupby("metodo"):
            eixo.scatter(g[col], g["f1_val"], s=24, alpha=0.7, color=cores[m], label=m)
        eixo.set_xscale(esc)
        eixo.set_xlabel(col)
        eixo.set_ylabel("F1-macro (validacao)")
        eixo.grid(True, linestyle="--", alpha=0.5)
    ax.ravel()[0].legend(fontsize=8)
    for eixo, col in zip(ax.ravel()[3:], ["unidades", "batch", "ativacao"]):
        cats = sorted(df[col].unique(), key=(str if col == "ativacao" else float))   # ordem numerica
        eixo.boxplot([df.loc[df[col] == c, "f1_val"] for c in cats])
        eixo.set_xticks(range(1, len(cats) + 1))
        eixo.set_xticklabels([str(c) for c in cats])
        eixo.set_xlabel(col)
        eixo.set_ylabel("F1-macro (validacao)")
        eixo.grid(axis="y", linestyle="--", alpha=0.5)
    fig.suptitle("Sensibilidade do F1 de validacao aos hiper-parametros (todas as avaliacoes)")
    plt.tight_layout()
    plt.savefig(caminho, dpi=150)
    plt.close()


def g_fracoes(df, caminho):
    r = df.groupby("fracao_pct").agg(val_m=("f1_val", "mean"), val_s=("f1_val", "std"),
                                    te_m=("f1_teste", "mean"), te_s=("f1_teste", "std")).fillna(0).reset_index()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(r.fracao_pct, r.val_m, yerr=r.val_s, marker="o", capsize=3, label="Validacao")
    ax.errorbar(r.fracao_pct, r.te_m, yerr=r.te_s, marker="s", capsize=3, label="Teste (so analise)")
    ax.set_xticks(r.fracao_pct)
    ax.set_xlabel("% do conjunto de treino")
    ax.set_ylabel("F1-macro")
    ax.set_title("Impacto do tamanho do treino (media e desvio, 3 sementes)", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig(caminho, dpi=150)
    plt.close()


def g_curvas(hist, caminho):
    ep = range(1, len(hist["loss"]) + 1)
    fig, eixos = plt.subplots(1, 2, figsize=(10, 4))
    for eixo, k, t in [(eixos[0], "loss", "Loss"), (eixos[1], "accuracy", "Accuracy")]:
        eixo.plot(ep, hist[k], label="Treino")
        eixo.plot(ep, hist["val_" + k], label="Validacao")
        eixo.set_title(f"Camadas de topo: {t}")
        eixo.set_xlabel("Epoca")
        eixo.grid(True, linestyle="--", alpha=0.5)
        eixo.legend()
    plt.tight_layout()
    plt.savefig(caminho, dpi=150)
    plt.close()


def g_matrizes(y, prev, nomes, pasta):
    for norm, suf, fmt in [(None, "", "d"), ("true", "_Normalizada", ".2f")]:
        cm = confusion_matrix(y, prev, normalize=norm, labels=np.arange(len(nomes)))
        fig, ax = plt.subplots(figsize=(8.5, 7))
        rotulos = [textwrap.fill(n, 14) for n in nomes]        # nomes compridos em varias linhas (sem sobreposicao)
        ConfusionMatrixDisplay(cm, display_labels=rotulos).plot(ax=ax, xticks_rotation=0, colorbar=False,
                                                                values_format=fmt, cmap="Blues")
        ax.set_title("Matriz de confusao - modelo final (teste)")
        ax.set_xlabel("Classe prevista")
        ax.set_ylabel("Classe real")
        plt.tight_layout()
        plt.savefig(pasta / f"Matriz_Confusao_Final{suf}.png", dpi=200)
        plt.close()


def escrever_excel(caminho, folhas, imagens):
    from openpyxl.drawing.image import Image as XlImage
    from openpyxl.utils import get_column_letter

    with pd.ExcelWriter(caminho, engine="openpyxl") as w:
        for nome, df in folhas.items():
            nome = nome[:31]
            df.to_excel(w, sheet_name=nome, index=False)
            ws = w.sheets[nome]
            for j, col in enumerate(df.columns, 1):
                larg = max([len(str(col))] + [len(str(v)) for v in df[col].head(200)]) + 2
                ws.column_dimensions[get_column_letter(j)].width = min(larg, 60)
            ws.freeze_panes = "A2"
        ws = w.book.create_sheet("Graficos")
        linha = 1
        for img in imagens:
            if not Path(img).exists():
                continue
            im = XlImage(str(img))
            fator = 760 / im.width
            im.width, im.height = 760, int(im.height * fator)
            ws.add_image(im, f"A{linha}")
            linha += int(im.height / 20) + 3


# ======================================================================================
# Execucao principal
# ======================================================================================
def main():
    a = ler_args()
    if a.n_agentes < 3:
        raise SystemExit("--n-agentes tem de ser >= 3 (o GWO usa os 3 melhores lobos: alfa, beta e delta)")
    t_inicio = time.time()
    tf.get_logger().setLevel("ERROR")
    keras.utils.set_random_seed(SEED)
    out = Path(a.out)
    pasta_g, pasta_r, pasta_c = out / "Graficos", out / "Relatorios", out / "Cache"
    pasta_m = Path(a.modelo_dir)
    a.pasta_cache = pasta_c
    for p in (out, pasta_g, pasta_r, pasta_c, pasta_m):
        p.mkdir(parents=True, exist_ok=True)

    # ---------- 1. Dados ----------
    print("\n===== 1. Dados =====")
    if a.splits_dir:
        classes, caminhos, y, i_tr, i_val, i_te = listar_splits(a.splits_dir)
        print(f"Split JA existente lido de: {a.splits_dir}")
    else:
        classes, caminhos, y = listar_imagens(a.data_dir)
        i_tr = i_val = i_te = None
    nomes = curtos(classes)
    K = len(classes)
    print(f"{len(caminhos)} imagens, {K} classes: {classes}")

    qual, corrompidas = analisar_qualidade(caminhos, y, classes)
    if corrompidas:
        print(f"ATENCAO: {len(corrompidas)} ficheiros ilegiveis foram removidos:")
        for p, e in corrompidas[:10]:
            print("   ", p, e)
        ok = qual["idx"].to_numpy()
        mapa = -np.ones(len(caminhos), dtype=int)
        mapa[ok] = np.arange(len(ok))
        caminhos, y = caminhos[ok], y[ok]
        qual["idx"] = np.arange(len(qual))
        if i_tr is not None:
            i_tr, i_val, i_te = [np.sort(mapa[i][mapa[i] >= 0]) for i in (i_tr, i_val, i_te)]
    if a.split_agrupado:
        grupos = grupos_de(caminhos, y)
        i_tr, i_val, i_te = dividir_agrupado(y, grupos)
        print(f"Split REFEITO agrupando versoes da mesma foto: {len(set(grupos))} fotos originais distintas")
        for nome, idx in (("treino", i_tr), ("validacao", i_val), ("teste", i_te)):
            print(f"  {nome:10s}: {len(idx):5d} imagens, {len(set(grupos[idx])):4d} fotos originais, "
                  f"por classe {np.bincount(y[idx], minlength=len(classes)).tolist()}")
    elif i_tr is None:
        i_tr, i_val, i_te = dividir(y)
    exportar_split(caminhos, y, classes, i_tr, i_val, i_te, a.exportar_split, pasta_r)
    print(f"Treino={len(i_tr)}  Validacao={len(i_val)}  Teste={len(i_te)}")
    t_qual = resumo_qualidade(qual, corrompidas, i_tr, i_val, i_te)
    print(t_qual.to_string(index=False))

    # ---------- 2. Features ----------
    print("\n===== 2. Base pre-treinada e features =====")
    base, pre = criar_base(a.backbone, a.img_size, a.pesos)
    extrator = criar_extrator(base, pre, a.img_size)
    print(f"{a.backbone}: {base.count_params():,} parametros (congelados), vetor de {base.output_shape[-1]} features")
    cache = pasta_c / f"features_{a.backbone}_{a.img_size}_{a.pesos}{'_agrupado' if a.split_agrupado else ''}.npz"
    feats, feats_aug = obter_features(a, extrator, caminhos, i_tr, cache)
    Xv, yv = feats[i_val], y[i_val]
    Xte, yte = feats[i_te], y[i_te]

    Xopt, yopt = balancear(i_tr, y, feats, feats_aug, a.balanceamento, SEED)
    dist = pd.DataFrame({
        "Classe": classes,
        "Total": np.bincount(y, minlength=K),
        "Treino (original)": np.bincount(y[i_tr], minlength=K),
        "Treino (balanceado)": np.bincount(yopt, minlength=K),
        "Validacao": np.bincount(yv, minlength=K),
        "Teste": np.bincount(yte, minlength=K),
    })
    print(dist.to_string(index=False))
    g_distribuicao(dist, nomes, pasta_g / "Distribuicao_Classes.png")

    # ---------- 3. Otimizacao do topo ----------
    print("\n===== 3. Otimizacao das camadas de topo =====")
    orc = a.n_agentes * (a.n_iter + 1)
    dados = (Xopt, yopt, Xv, yv, K)
    objs, tempos = {}, {}
    objs["PSO"], tempos["PSO"] = correr_swarm(
        "PSO", lambda f: pso(a.n_agentes, f, 0.0, 1.0, DIM, a.n_iter, w=0.7, c1=1.5, c2=1.5), dados, orc, a)
    objs["GWO"], tempos["GWO"] = correr_swarm(
        "GWO", lambda f: gwo(a.n_agentes, f, 0.0, 1.0, DIM, a.n_iter), dados, orc, a)
    objs["Random"], tempos["Random"] = correr_random(dados, orc, a)
    objs["Grid"], tempos["Grid"] = correr_grid(dados, a)

    todas = pd.DataFrame([r for o in objs.values() for r in o.historico])
    resumo_opt = []
    for n, o in objs.items():
        h = pd.DataFrame(o.historico)
        melhor = h.loc[h.f1_val.idxmax()]
        resumo_opt.append({"metodo": n, "orcamento_max_treinos": o.orcamento, "treinos_distintos": len(h),
                           "chamadas_funcao": o.chamadas, "chamadas_cortadas": o.cortadas,
                           "melhor_f1_val": melhor.f1_val, "media_f1_val": round(h.f1_val.mean(), 4),
                           "mediana_f1_val": round(h.f1_val.median(), 4),
                           "avaliacao_do_melhor": int(melhor.avaliacao),
                           **{f"melhor_{k}": melhor[k] for k in NOMES_HP},
                           "tempo_total_s": round(tempos[n], 1)})
    resumo_opt = pd.DataFrame(resumo_opt)
    print(resumo_opt[["metodo", "treinos_distintos", "melhor_f1_val", "media_f1_val", "tempo_total_s"]].to_string(index=False))

    melhor_global = todas.loc[todas.f1_val.idxmax()]
    hp_final = {k: (melhor_global[k].item() if hasattr(melhor_global[k], "item") else melhor_global[k]) for k in NOMES_HP}
    hp_final["unidades"], hp_final["batch"] = int(hp_final["unidades"]), int(hp_final["batch"])
    print(f"\nMelhor configuracao (validacao): {hp_final}  [{melhor_global.metodo}, F1_val={melhor_global.f1_val}]")

    # sensibilidade: correlacao de Spearman e medias por categoria
    num = todas[["lr", "dropout", "unidades", "batch", "l2", "f1_val"]].astype(float).copy()
    num["lr"], num["l2"] = np.log10(num["lr"]), np.log10(num["l2"])
    sens = num.corr(method="spearman")["f1_val"].drop("f1_val").rename("spearman_com_f1_val").reset_index()
    sens.columns = ["hiperparametro", "spearman_com_f1_val"]
    sens["spearman_com_f1_val"] = sens["spearman_com_f1_val"].round(3)
    sens_cat = todas.groupby("ativacao").f1_val.agg(["mean", "std", "count"]).round(4).reset_index()
    sens_un = todas.groupby("unidades").f1_val.agg(["mean", "std", "count"]).round(4).reset_index()
    sens_bs = todas.groupby("batch").f1_val.agg(["mean", "std", "count"]).round(4).reset_index()
    g_convergencia({n: o.historico for n, o in objs.items()}, pasta_g / "Convergencia_Otimizacao.png")
    g_comparacao_metodos(todas, pasta_g / "Comparacao_Metodos.png")
    g_sensibilidade(todas, pasta_g / "Sensibilidade_Hiperparametros.png")

    # ---------- 4. Fracoes do treino e balanceamento ----------
    print("\n===== 4. Tamanho do treino e balanceamento =====")
    linhas, melhor_run = [], None
    for frac in sorted(a.fracoes):
        sub = subconjunto(i_tr, y, frac)
        for s in a.seeds_final:
            X, yb = balancear(sub, y, feats, feats_aug, a.balanceamento, s)
            m, h = treinar_cabeca(X, yb, Xv, yv, hp_final, K, s, a.epocas_final, 8)
            pv, pt = m.predict(Xv, batch_size=1024, verbose=0), m.predict(Xte, batch_size=1024, verbose=0)
            mv, mt = calcular_metricas(yv, pv, K), calcular_metricas(yte, pt, K)
            linhas.append({"fracao_pct": int(round(frac * 100)), "semente": s, "imagens_treino_original": len(sub),
                           "imagens_treino_balanceado": len(yb), "epocas": len(h["loss"]),
                           "f1_val": round(mv["f1_macro"], 4), "acc_val": round(mv["accuracy"], 4),
                           "f1_teste": round(mt["f1_macro"], 4), "acc_teste": round(mt["accuracy"], 4)})
            print(f"  {int(round(frac * 100)):3d}% semente {s}: F1_val={mv['f1_macro']:.4f}  (treino {len(sub)} -> {len(yb)})")
            if melhor_run is None or mv["f1_macro"] >= melhor_run["f1_val"]:      # escolha SO pela validacao
                melhor_run = {"f1_val": mv["f1_macro"], "frac": frac, "seed": s, "modelo": m, "hist": h, "pt": pt}
    fr = pd.DataFrame(linhas)
    fr_res = fr.groupby("fracao_pct").agg(
        imagens_treino=("imagens_treino_original", "first"), f1_val_media=("f1_val", "mean"), f1_val_std=("f1_val", "std"),
        f1_teste_media=("f1_teste", "mean"), f1_teste_std=("f1_teste", "std"), acc_teste_media=("acc_teste", "mean")
    ).round(4).reset_index()
    g_fracoes(fr, pasta_g / "Impacto_Tamanho_Treino.png")

    abl = []
    for estrat in ["none", "oversample", "undersample"]:
        for s in a.seeds_final:
            X, yb = balancear(i_tr, y, feats, feats_aug, estrat, s)
            m, h = treinar_cabeca(X, yb, Xv, yv, hp_final, K, s, a.epocas_final, 8)
            mv = calcular_metricas(yv, m.predict(Xv, batch_size=1024, verbose=0), K)
            mt = calcular_metricas(yte, m.predict(Xte, batch_size=1024, verbose=0), K)
            abl.append({"balanceamento": estrat, "semente": s, "imagens_treino": len(yb),
                        "f1_val": round(mv["f1_macro"], 4), "recall_macro_val": round(mv["recall_macro"], 4),
                        "f1_teste": round(mt["f1_macro"], 4), "recall_macro_teste": round(mt["recall_macro"], 4)})
    abl = pd.DataFrame(abl)
    abl_res = abl.groupby("balanceamento").agg(["mean", "std"]).round(4)
    abl_res.columns = ["_".join(c) for c in abl_res.columns]
    abl_res = abl_res.drop(columns=["semente_mean", "semente_std"]).reset_index()
    print(abl_res.to_string(index=False))

    # ---------- 5. Modelo final ----------
    print("\n===== 5. Modelo final =====")
    print(f"Escolhido pela validacao: {int(melhor_run['frac'] * 100)}% do treino, semente {melhor_run['seed']}, "
          f"F1_val={melhor_run['f1_val']:.4f}")
    cabeca = melhor_run["modelo"]
    modelo = montar_modelo(base, pre, cabeca, a.img_size)
    ft_info = {"aplicado": False, "val_antes": None, "val_depois": None}
    if a.finetune:
        manteve, antes, depois = afinar(a, modelo, base, caminhos, y, i_tr, i_val)
        ft_info = {"aplicado": bool(manteve), "val_antes": round(float(antes), 4), "val_depois": round(float(depois), 4)}

    # ---------- 6. Persistencia + avaliacao final no TESTE (modelo recarregado do disco) ----------
    print("\n===== 6. Persistencia e avaliacao no conjunto de teste =====")
    caminho_modelo = pasta_m / "roadsafe_model.keras"
    modelo.save(caminho_modelo)
    recarregado = keras.models.load_model(caminho_modelo)
    pt_final = prever_imagens(recarregado, caminhos[i_te], a.img_size)
    if not ft_info["aplicado"]:
        conc = float(np.mean(pt_final.argmax(1) == melhor_run["pt"].argmax(1)))
        dif = float(np.abs(pt_final - melhor_run["pt"]).max())
        print(f"Verificacao: modelo guardado vs cabeca sobre features -> concordancia {conc:.4f}, dif. max. prob. {dif:.2e}")
    met = calcular_metricas(yte, pt_final, K)
    prev = pt_final.argmax(1)
    print("Metricas no TESTE:", {k: round(v, 4) for k, v in met.items()})
    rel_txt = classification_report(yte, prev, target_names=classes, digits=3, zero_division=0)
    print(rel_txt)
    (pasta_r / "Relatorio_Classificacao_Final.txt").write_text(rel_txt, encoding="utf-8")
    rel_df = pd.DataFrame(classification_report(yte, prev, target_names=classes, zero_division=0,
                                                output_dict=True)).T.round(4).reset_index().rename(columns={"index": "classe"})
    cm = confusion_matrix(yte, prev, labels=np.arange(K))
    cm_df = pd.DataFrame(cm, index=[f"Real: {n}" for n in nomes], columns=[f"Prev: {n}" for n in nomes]).reset_index()
    cm_df = cm_df.rename(columns={"index": ""})
    g_matrizes(yte, prev, nomes, pasta_g)
    g_curvas(melhor_run["hist"], pasta_g / "Curvas_Treino_Final.png")

    config = {
        "classes": classes, "classes_curtas": nomes, "img_size": a.img_size, "backbone": a.backbone,
        "pesos_base": a.pesos, "balanceamento": a.balanceamento, "hiperparametros_topo": hp_final,
        "fracao_treino_final": melhor_run["frac"], "semente_final": melhor_run["seed"],
        "fine_tuning": ft_info,
        "entrada_modelo": "imagem RGB 0-255, redimensionada com tf.image.resize para (img_size, img_size); "
                          "o pre-processamento esta DENTRO do modelo",
        "metricas_teste": {k: round(v, 4) for k, v in met.items()},
    }
    (pasta_m / "classes.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Modelo e artefactos guardados em: {pasta_m}/")

    # ---------- 7. Excel ----------
    resumo = pd.DataFrame([
        ("Backbone", a.backbone), ("Pesos da base", a.pesos), ("Resolucao", f"{a.img_size}x{a.img_size}"),
        ("Imagens (treino/val/teste)", f"{len(i_tr)} / {len(i_val)} / {len(i_te)}"),
        ("Balanceamento", a.balanceamento),
        ("Split", "AGRUPADO por foto original (70/15/15, StratifiedGroupKFold, sem fuga)" if a.split_agrupado
         else (f"existente: {a.splits_dir}" if a.splits_dir else "feito pelo script (70/15/15, random_state=42)")),
        ("Agentes x iteracoes (PSO/GWO)", f"{a.n_agentes} x {a.n_iter}"),
        ("Orcamento por metodo (treinos distintos)", orc), ("Grid (configuracoes)", len(objs["Grid"].historico)),
        ("Melhor configuracao", json.dumps(hp_final)), ("Melhor metodo (val)", melhor_global.metodo),
        ("F1-macro validacao (melhor da pesquisa)", float(melhor_global.f1_val)),
        ("Modelo final: % treino / semente", f"{int(melhor_run['frac'] * 100)}% / {melhor_run['seed']}"),
        ("Fine-tuning", json.dumps(ft_info)),
        *[(f"TESTE {k}", round(v, 4)) for k, v in met.items()],
        ("Tempo total (min)", round((time.time() - t_inicio) / 60, 1)),
    ], columns=["Campo", "Valor"])
    escrever_excel(out / "Resultados_Meta3.xlsx", {
        "Resumo": resumo, "Dataset": dist, "Qualidade_Imagens": t_qual,
        "Opt_Todas": todas, "Resumo_Otimizacao": resumo_opt,
        "Opt_PSO": pd.DataFrame(objs["PSO"].historico), "Opt_GWO": pd.DataFrame(objs["GWO"].historico),
        "Opt_Random": pd.DataFrame(objs["Random"].historico), "Opt_Grid": pd.DataFrame(objs["Grid"].historico),
        "Sensibilidade_Spearman": sens, "Sens_Ativacao": sens_cat, "Sens_Unidades": sens_un, "Sens_Batch": sens_bs,
        "Fracoes_Treino": fr, "Fracoes_Resumo": fr_res, "Ablacao_Balanceamento": abl, "Ablacao_Resumo": abl_res,
        "Teste_Final": pd.DataFrame([met]).round(4), "Relatorio_Classes": rel_df, "Matriz_Confusao": cm_df,
    }, [pasta_g / n for n in ["Distribuicao_Classes.png", "Convergencia_Otimizacao.png", "Comparacao_Metodos.png",
                              "Sensibilidade_Hiperparametros.png", "Impacto_Tamanho_Treino.png",
                              "Curvas_Treino_Final.png", "Matriz_Confusao_Final.png",
                              "Matriz_Confusao_Final_Normalizada.png"]])
    print(f"\nExcel: {out / 'Resultados_Meta3.xlsx'}")
    print(f"Concluido em {(time.time() - t_inicio) / 60:.1f} min")


if __name__ == "__main__":
    main()
