# RoadSafe · Classificador de anomalias em estradas (IC 26-27, Meta 3)

Aplicação web (Streamlit) que classifica fotografias de anomalias em estradas com um modelo de
**transfer learning** (base pré-treinada em ImageNet + camadas de topo otimizadas).

**Link da aplicação:** https://roadsafe-ic-meta3.streamlit.app/

**Repositório GitHub:** https://github.com/Maumau230/IC/tree/main/Meta3/app

## Utilização
1. Separador **Carregar imagens**: escolhe uma ou várias imagens JPG/PNG.
2. Separador **Câmara**: tira uma fotografia (o browser pede permissão; requer HTTPS ou localhost).
3. Para cada imagem a app mostra a imagem, a **classe prevista** e a **probabilidade de cada classe**.
4. O **histórico** da sessão permite testar várias imagens de seguida e descarregar um CSV.

## Estrutura
```
app.py              interface (Streamlit)
inferencia.py       carregamento do modelo, pré-processamento e previsão
requirements.txt    dependências (mesma versão de TensorFlow do treino!)
modelo/
  roadsafe_model.keras   modelo de ponta a ponta (recebe RGB 0-255; pré-processamento incluído)
  classes.json           classes, tamanho de entrada, hiperparâmetros e métricas de teste
```

## Correr localmente
```
pip install -r requirements.txt
streamlit run app.py
```

## Publicar (Streamlit Community Cloud)
1. Cria um repositório **público** no GitHub com os ficheiros acima (incluindo a pasta `modelo/`).
   O ficheiro do modelo tem de ter **menos de 100 MB** (a MobileNetV2 fica bem abaixo).
2. Em https://share.streamlit.io inicia sessão com o GitHub → *Create app* → escolhe o repositório,
   o ramo e `app.py` como ficheiro principal.
3. Em *Advanced settings* escolhe **Python 3.12** (compatível com TensorFlow).
4. No `requirements.txt` usa a **mesma versão de TensorFlow** com que treinaste
   (`pip show tensorflow` no teu PC). Para a nuvem usa `tensorflow-cpu` com essa versão.
5. *Deploy*. Abre o link num separador anónimo para confirmar que é público e funciona.
6. Cola o link no topo deste README e no relatório.

> A nuvem gratuita adormece apps inativas: abre o link antes da defesa para o "acordar" (o primeiro
> arranque demora cerca de um minuto).

## Alternativa: Hugging Face Spaces
Cria um Space (SDK Streamlit), carrega os mesmos ficheiros e usa o mesmo `requirements.txt`.
