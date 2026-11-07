# RoadSafe — Inteligência Computacional 2026/27 (ISEC, LEI)

Classificação de anomalias em infraestruturas rodoviárias com redes neuronais convolucionais (Meta I) e otimização de híper-parâmetros com Inteligência de Enxame — PSO e GWO (Meta II).

## Estrutura do Repositório

```
IC/
├── Documentos/
│   ├── Enunciado_Projeto_Meta1.pdf
│   └── Enunciado_Projeto_Meta2.pdf
├── Resultados/                         # Resultados obtidos na Meta I
├── Resultados_Meta2/                   # Resultados experimentais da Meta II
│   ├── Convergencia/                   # Gráfico de convergência PSO vs GWO
│   ├── Curvas/                         # Curvas de treino/validação (Loss e Accuracy)
│   ├── Matrizes/                       # Matrizes de confusão normais e normalizadas
│   ├── Modelos/                        # Modelos treinados (.keras)
│   └── Relatorios/                     # CSVs comparativos e relatórios por classe
├── Road Issues/                        # Dataset de 6113 imagens (não incluir na submissão Moodle)
├── Gerar_Matriz_CNN_B.py               # Script auxiliar da Meta I
├── IC.pyproj                           # Ficheiro de projeto do Visual Studio
├── RoadSafe_Meta1.py                   # Script de treino da Meta I
├── RoadSafe_Meta2.py                   # Script principal de otimização da Meta II
├── Relatorio_Meta2.docx                # Relatório Técnico Final (10 páginas, Times 12 pt)
├── Relatorio_Meta2.md                  # Versão Markdown do Relatório Técnico
├── Anexo_IAG.docx                      # Relatório Anexo de Utilização de IA Generativa
├── Anexo_IAG.md                        # Versão Markdown do Anexo de IA Generativa
└── README.md
```

## Requisitos de Ambiente

- Python 3.10+ (testado em Python 3.12 64-bit)
- `tensorflow` / `keras`, `scikit-learn`, `numpy`, `pandas`, `matplotlib`, `python-docx`
- `SwarmPackagePy`:
  ```bash
  pip install --no-build-isolation SwarmPackagePy
  ```

## Como Executar

```bash
python RoadSafe_Meta2.py
```
*O script deve ser executado no diretório que contém a pasta de dados `Road Issues/`.*

---

## Síntese dos Resultados da Meta II

| Métrica / Parâmetro | CNN_Referência (25 ep) | CNN_B_cw (Meta I, 40 ep) | CNN_Otimizada_PSO | CNN_Otimizada_GWO |
|---|---|---|---|---|
| **Algoritmo de Otimização** | Nenhum (Baseline) | Nenhum (Histórico) | **PSO** | **GWO** |
| **Taxa de Aprendizagem ($lr$)** | 0.0005 | 0.0005 | **0.000126** ($\log_{10} = -3.90$) | **0.003333** ($\log_{10} = -2.48$) |
| **Dropout** | 0.40 | 0.40 | **0.446** | **0.362** |
| **Neurónios Camada Densa** | 128 | 128 | **179** | **187** |
| **Parâmetros Totais** | 423,877 | 423,877 | 437,239 | 439,335 |
| **Treinos Reais na Busca** | 0 | — | **13** (23 chamadas, 10 em cache) | **16** (27 chamadas, 11 em cache) |
| **Tempo de Otimização** | 0.0 s | — | **742.1 s** (~12.4 min) | **912.5 s** (~15.2 min) |
| **Épocas Treino Final** | 25 (todas) | 40 (todas) | **11** (EarlyStopping) | **14** (EarlyStopping) |
| **Tempo de Treino Final** | 2737.7 s (~45.6 min) | — | **1206.0 s** (~20.1 min) | **1558.1 s** (~26.0 min) |
| **Acurácia Global (Accuracy)** | 68.59% | 71.21% | **74.37%** (+5.78% vs Ref) | 66.09% (-2.50% vs Ref) |
| **F1-Score Macro** | 0.5150 | 0.5016 | 0.4971 | 0.4295 |
| **AUC-ROC (Macro OVR)** | 0.8823 | 0.8757 | 0.8547 | 0.7983 |

**Conclusão Principal:** O **PSO** foi o modelo vencedor com **74.37% de acurácia no teste**, superando o baseline e o modelo da Meta I em apenas 11 épocas de treino. O GWO sofreu do "Paradoxo do GWO": embora tenha obtido a menor perda na busca rápida de 2 épocas com taxa agressiva ($lr=0.003333$), essa taxa desestabilizou o treino final de 25 épocas, resultando em menor acurácia (66.09%).

---

## Instruções para a Entrega no Moodle

Conforme estipulado no enunciado da Meta II:
1. Submeter no Moodle num **único ficheiro ZIP** até 8 de Novembro de 2026 às 20h00;
2. O ZIP deve conter:
   - Código Python (`RoadSafe_Meta2.py`, `RoadSafe_Meta1.py`, `Gerar_Matriz_CNN_B.py`, `IC.pyproj`, `README.md`);
   - Pasta `Documentos/` (com os enunciados);
   - Pasta `Resultados_Meta2/` (gráficos, relatórios CSV/TXT e modelos .keras);
   - Pasta `Resultados/` (Meta I);
   - Relatório Técnico (`Relatorio_Meta2.docx` ou `Relatorio_Meta2.pdf`);
   - Relatório Anexo de IA Generativa (`Anexo_IAG.docx` ou `Anexo_IAG.pdf`).
3. **Atenção:** **NÃO incluir** a pasta `Road Issues/` no ZIP de entrega (devido ao tamanho volumoso das imagens).
