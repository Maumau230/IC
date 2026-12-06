"""
RoadSafe - classificador de anomalias em estradas (Meta 3, IC 26-27).

Funcionalidades (enunciado):
  i.   carregar uma ou varias imagens (ficheiro) ou tirar uma fotografia (camara);
  ii.  mostrar a imagem submetida;
  iii. classificar com o modelo previamente treinado e guardado;
  iv.  mostrar a classe prevista e a probabilidade de cada classe;
  v.   testar varias imagens de forma sucessiva (historico da sessao).

Correr localmente:  streamlit run app.py
"""
import hashlib
from datetime import datetime

import pandas as pd
import streamlit as st

from inferencia import carregar_artefactos, preparar_imagem, prever

st.set_page_config(page_title="RoadSafe - Classificador de anomalias", page_icon="🛣️", layout="wide")


@st.cache_resource(show_spinner="A carregar o modelo...")
def obter_modelo():
    return carregar_artefactos()


try:
    modelo, cfg = obter_modelo()
except Exception as e:  # noqa: BLE001
    st.error("Nao foi possivel carregar o modelo (pasta `modelo/` com `roadsafe_model.keras` e `classes.json`).")
    st.exception(e)
    st.stop()

CLASSES = cfg["classes_curtas"]
IMG = int(cfg["img_size"])

if "historico" not in st.session_state:
    st.session_state.historico = []
if "vistos" not in st.session_state:
    st.session_state.vistos = set()
if "probs" not in st.session_state:
    st.session_state.probs = {}
if "chave_upload" not in st.session_state:
    st.session_state.chave_upload = 0

# ------------------------------------------------------------------ barra lateral
with st.sidebar:
    st.header("Sobre o modelo")
    st.write(f"**Base pre-treinada:** {cfg['backbone']}")
    st.write(f"**Entrada:** {IMG}x{IMG} px (RGB)")
    st.write("**Classes:**")
    for c in CLASSES:
        st.write(f"- {c}")
    m = cfg.get("metricas_teste", {})
    if m:
        st.write("**Desempenho no conjunto de teste:**")
        st.write(f"Accuracy {m.get('accuracy', 0):.3f} · F1-macro {m.get('f1_macro', 0):.3f}")
    limiar = st.slider("Aviso de baixa confianca abaixo de", 0.30, 0.95, 0.60, 0.05)
    if st.button("Limpar historico e imagens"):
        st.session_state.historico = []
        st.session_state.vistos = set()
        st.session_state.probs = {}
        st.session_state.chave_upload += 1
        st.rerun()

st.title("🛣️ RoadSafe · Classificador de anomalias em estradas")
st.caption("Carrega uma ou varias fotografias, ou usa a camara. O modelo devolve a classe prevista e a "
           "probabilidade de cada classe. Foi treinado apenas com as classes listadas; uma imagem fora deste "
           "dominio e sempre atribuida a uma delas.")


def classificar_e_mostrar(nome, dados, origem):
    """Prepara a imagem, classifica, mostra o resultado e regista-o no historico (sem repetir a mesma imagem)."""
    try:
        imagem, arr = preparar_imagem(dados, IMG)
    except Exception:  # noqa: BLE001
        st.error(f"Nao foi possivel ler a imagem **{nome}**. Usa JPG ou PNG validos.")
        return
    chave = origem + hashlib.md5(dados).hexdigest()
    # a inferencia corre UMA vez por imagem (mexer no slider nao volta a classificar)
    if chave not in st.session_state.probs:
        st.session_state.probs[chave] = prever(modelo, [arr])[0]
    probs = st.session_state.probs[chave]
    i = int(probs.argmax())
    col_img, col_res = st.columns([1, 1])
    with col_img:
        st.image(imagem, caption=nome, width="stretch")
    with col_res:
        st.success(f"**Classe prevista:** {CLASSES[i]}  \n**Confianca:** {probs[i] * 100:.1f}%")
        if probs[i] < limiar:
            st.warning("Confianca baixa: o resultado deve ser tratado com cautela.")
        tabela = pd.DataFrame({"Classe": CLASSES, "Probabilidade": probs * 100}).sort_values(
            "Probabilidade", ascending=False)
        st.dataframe(tabela, hide_index=True, width="stretch", column_config={
            "Probabilidade": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100)})
    if chave not in st.session_state.vistos:
        st.session_state.vistos.add(chave)
        st.session_state.historico.append({
            "hora": datetime.now().strftime("%H:%M:%S"), "origem": origem, "ficheiro": nome,
            "classe_prevista": CLASSES[i], "confianca_%": round(float(probs[i]) * 100, 1),
            **{f"p_{c}_%": round(float(p) * 100, 1) for c, p in zip(CLASSES, probs)}})


aba_ficheiros, aba_camara = st.tabs(["📁 Carregar imagens", "📷 Câmara"])

with aba_ficheiros:
    ficheiros = st.file_uploader("Escolhe uma ou varias imagens (JPG/PNG)", type=["jpg", "jpeg", "png"],
                                 accept_multiple_files=True, key=f"upload_{st.session_state.chave_upload}")
    for f in ficheiros or []:
        with st.container(border=True):
            classificar_e_mostrar(f.name, f.getvalue(), "ficheiro")

with aba_camara:
    foto = st.camera_input("Tira uma fotografia (cada nova fotografia e classificada e acrescentada ao historico)",
                          key=f"cam_{st.session_state.chave_upload}")
    if foto is not None:
        with st.container(border=True):
            classificar_e_mostrar("fotografia da camara", foto.getvalue(), "camara")

st.divider()
st.subheader("Historico desta sessao")
if st.session_state.historico:
    df = pd.DataFrame(st.session_state.historico)
    st.dataframe(df[["hora", "origem", "ficheiro", "classe_prevista", "confianca_%"]], hide_index=True,
                 width="stretch")
    st.download_button("Descarregar historico (CSV)", df.to_csv(index=False).encode("utf-8"),
                       "historico_previsoes.csv", "text/csv")
else:
    st.info("Ainda nao classificaste nenhuma imagem.")
