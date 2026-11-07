import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

PASTA_REL = Path("Resultados_Meta2/Relatorios")
PASTA_REL.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({'font.sans-serif': 'DejaVu Sans', 'font.size': 10})

# 1. Grafico Comparativo de Metricas Globais e Tempo
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=300)

modelos = ['CNN Ref (25 ep)', 'CNN Meta 1 (40 ep)', 'CNN PSO', 'CNN GWO']
cores = ['#7f8c8d', '#95a5a6', '#2980b9', '#e67e22']

# Subplot 1: Acuracia e F1-Score
x = np.arange(len(modelos))
width = 0.35

accs = [68.59, 71.21, 74.37, 66.09]
f1s = [51.50, 50.16, 49.71, 42.95]

rects1 = ax1.bar(x - width/2, accs, width, label='Acurácia (%)', color='#2980b9', alpha=0.9)
rects2 = ax1.bar(x + width/2, f1s, width, label='F1-Score Macro (%)', color='#27ae60', alpha=0.9)

ax1.set_ylabel('Percentagem (%)', fontsize=11, fontweight='bold')
ax1.set_title('Desempenho no Conjunto de Teste (917 imagens)', fontsize=12, fontweight='bold', pad=10)
ax1.set_xticks(x)
ax1.set_xticklabels(modelos, fontsize=9.5, fontweight='bold')
ax1.legend(loc='lower right', frameon=True)
ax1.set_ylim(0, 88)
ax1.grid(axis='y', linestyle='--', alpha=0.4)

for rect in rects1:
    h = rect.get_height()
    ax1.annotate(f'{h:.1f}%', xy=(rect.get_x() + rect.get_width() / 2, h),
                 xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold')

for rect in rects2:
    h = rect.get_height()
    ax1.annotate(f'{h:.1f}%', xy=(rect.get_x() + rect.get_width() / 2, h),
                 xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)

# Subplot 2: Tempos de Treino e Epocas
tempos_min = [2737.7/60, 40*110/60, 1206.0/60, 1558.1/60] # aprox 45.6, 73.3, 20.1, 26.0
epocas = [25, 40, 11, 14]

rects3 = ax2.bar(x - width/2, tempos_min, width, label='Tempo Treino (min)', color='#e74c3c', alpha=0.85)
rects4 = ax2.bar(x + width/2, epocas, width, label='Épocas Treinadas', color='#8e44ad', alpha=0.85)

ax2.set_ylabel('Minutos / Épocas', fontsize=11, fontweight='bold')
ax2.set_title('Esforço Computacional e Épocas até Convergência', fontsize=12, fontweight='bold', pad=10)
ax2.set_xticks(x)
ax2.set_xticklabels(modelos, fontsize=9.5, fontweight='bold')
ax2.legend(loc='upper right', frameon=True)
ax2.set_ylim(0, 85)
ax2.grid(axis='y', linestyle='--', alpha=0.4)

for rect in rects3:
    h = rect.get_height()
    ax2.annotate(f'{h:.1f}m', xy=(rect.get_x() + rect.get_width() / 2, h),
                 xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold')

for rect in rects4:
    h = rect.get_height()
    ax2.annotate(f'{int(h)} ep', xy=(rect.get_x() + rect.get_width() / 2, h),
                 xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)

plt.tight_layout()
graf_comp_path = PASTA_REL / "Grafico_Comparativo_Modelos.png"
plt.savefig(graf_comp_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"Gerado: {graf_comp_path}")

# 2. Grafico de Desempenho por Classe (F1 e Recall)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), dpi=300)

classes = ['Sign\n(269)', 'Damaged\n(101)', 'Parking\n(16)', 'Mixed\n(29)', 'Pothole\n(502)']
x = np.arange(len(classes))
width = 0.26

# F1-Scores
f1_ref = [0.922, 0.368, 0.413, 0.139, 0.734]
f1_pso = [0.785, 0.536, 0.345, 0.000, 0.820]
f1_gwo = [0.884, 0.390, 0.050, 0.074, 0.750]

ax1.bar(x - width, [v*100 for v in f1_ref], width, label='Referência (25 ep)', color='#7f8c8d')
ax1.bar(x, [v*100 for v in f1_pso], width, label='Otimizado PSO', color='#2980b9')
ax1.bar(x + width, [v*100 for v in f1_gwo], width, label='Otimizado GWO', color='#e67e22')

ax1.set_ylabel('F1-Score (%)', fontsize=11, fontweight='bold')
ax1.set_title('F1-Score por Classe no Conjunto de Teste', fontsize=12, fontweight='bold', pad=10)
ax1.set_xticks(x)
ax1.set_xticklabels(classes, fontsize=9.5, fontweight='bold')
ax1.legend(loc='upper right', frameon=True)
ax1.set_ylim(0, 105)
ax1.grid(axis='y', linestyle='--', alpha=0.4)

# Recall
rec_ref = [0.855, 0.505, 0.812, 0.241, 0.653]
rec_pso = [0.807, 0.515, 0.625, 0.000, 0.803]
rec_gwo = [0.818, 0.396, 0.062, 0.241, 0.673]

ax2.bar(x - width, [v*100 for v in rec_ref], width, label='Referência (25 ep)', color='#7f8c8d')
ax2.bar(x, [v*100 for v in rec_pso], width, label='Otimizado PSO', color='#27ae60')
ax2.bar(x + width, [v*100 for v in rec_gwo], width, label='Otimizado GWO', color='#e67e22')

ax2.set_ylabel('Recall / Sensibilidade (%)', fontsize=11, fontweight='bold')
ax2.set_title('Recall por Classe no Conjunto de Teste', fontsize=12, fontweight='bold', pad=10)
ax2.set_xticks(x)
ax2.set_xticklabels(classes, fontsize=9.5, fontweight='bold')
ax2.legend(loc='upper right', frameon=True)
ax2.set_ylim(0, 105)
ax2.grid(axis='y', linestyle='--', alpha=0.4)

# Destacar Pothole no recall do PSO
ax2.annotate('Ganho +15% recall\n(classe dominante)', xy=(4, 80.3), xytext=(2.9, 88),
             arrowprops=dict(facecolor='black', shrink=0.08, width=1, headwidth=6),
             fontsize=9, fontweight='bold', bbox=dict(boxstyle="round,pad=0.3", fc="#d5f5e3", ec="#27ae60", lw=1.5))

plt.tight_layout()
graf_cls_path = PASTA_REL / "Grafico_Desempenho_Por_Classe.png"
plt.savefig(graf_cls_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"Gerado: {graf_cls_path}")

# 3. Geracao de Tabelas Visuais como Imagens de Alta Qualidade
# Tabela 1 Visual (Parametros e Resultados)
fig, ax = plt.subplots(figsize=(13.5, 3.2), dpi=300)
ax.axis('off')

col_labels = ['Modelo', 'Algoritmo', 'lr', 'Dropout', 'Neurónios', 'Treinos Busca', 'Tempo Busca', 'Épocas', 'Tempo Treino', 'Acurácia', 'F1 Macro']
table_data = [
    ['CNN Referência (25 ep)', 'Nenhum', '0.0005', '0.40', '128', '0 (0 ch.)', '0.0 s', '25 (todas)', '2737.7 s (~45.6 m)', '68.59%', '0.5150'],
    ['CNN Meta I (40 ep)', 'Nenhum', '0.0005', '0.40', '128', '—', '—', '40 (todas)', '—', '71.21%', '0.5016'],
    ['CNN Otimizada PSO', 'PSO', '0.000126', '0.446', '179', '13 (23 ch.)', '742.1 s', '11 (EarlyStop)', '1206.0 s (~20.1 m)', '74.37%', '0.4971'],
    ['CNN Otimizada GWO', 'GWO', '0.003333', '0.362', '187', '16 (27 ch.)', '912.5 s', '14 (EarlyStop)', '1558.1 s (~26.0 m)', '66.09%', '0.4295'],
]

tab = ax.table(cellText=table_data, colLabels=col_labels, loc='center', cellLoc='center')
tab.auto_set_font_size(False)
tab.set_fontsize(9.5)
tab.scale(1.0, 1.8)

# Formatacao de cores
for j in range(len(col_labels)):
    cell = tab[0, j]
    cell.set_facecolor('#1f4e78')
    cell.get_text().set_color('white')
    cell.get_text().set_weight('bold')

for i in range(len(table_data)):
    bg = '#eaf2f8' if i == 2 else ('#f9f9f9' if i % 2 == 1 else 'white')
    for j in range(len(col_labels)):
        c = tab[i+1, j]
        c.set_facecolor(bg)
        if i == 2 and j in [0, 9]:
            c.get_text().set_weight('bold')
            c.get_text().set_color('#1b4f72')

plt.title('Tabela 1: Resumo Comparativo dos Hiperparâmetros, Esforço Computacional e Desempenho no Teste', 
          fontsize=11.5, fontweight='bold', pad=12)

tbl1_path = PASTA_REL / "Tabela_Visual_Comparativa.png"
plt.savefig(tbl1_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"Gerado: {tbl1_path}")

# Tabela 2 Visual (Métricas por Classe)
fig, ax = plt.subplots(figsize=(13.5, 4.0), dpi=300)
ax.axis('off')

col_labels_cls = ['Classe de Anomalia', 'Suporte', 'Prec. (Ref)', 'Recall (Ref)', 'F1 (Ref)', 'Prec. (PSO)', 'Recall (PSO)', 'F1 (PSO)', 'Prec. (GWO)', 'Recall (GWO)', 'F1 (GWO)']
table_data_cls = [
    ['Broken Road Sign', '269', '1.000', '0.855', '0.922', '0.764', '0.807', '0.785', '0.961', '0.818', '0.884'],
    ['Damaged Road', '101', '0.290', '0.505', '0.368', '0.559', '0.515', '0.536', '0.385', '0.396', '0.390'],
    ['Illegal Parking', '16', '0.277', '0.812', '0.413', '0.238', '0.625', '0.345', '0.042', '0.062', '0.050'],
    ['Mixed Issues', '29', '0.097', '0.241', '0.139', '0.000', '0.000', '0.000', '0.043', '0.241', '0.074'],
    ['Pothole Issues', '502', '0.837', '0.653', '0.734', '0.838', '0.803', '0.820', '0.847', '0.673', '0.750'],
    ['Média Macro', '917', '0.500', '0.613', '0.515', '0.480', '0.550', '0.497', '0.456', '0.438', '0.430'],
    ['Acurácia Global', '917', '—', '—', '68.59%', '—', '—', '74.37%', '—', '—', '66.09%'],
]

tab2 = ax.table(cellText=table_data_cls, colLabels=col_labels_cls, loc='center', cellLoc='center')
tab2.auto_set_font_size(False)
tab2.set_fontsize(9.5)
tab2.scale(1.0, 1.7)

for j in range(len(col_labels_cls)):
    cell = tab2[0, j]
    cell.set_facecolor('#1f4e78')
    cell.get_text().set_color('white')
    cell.get_text().set_weight('bold')

for i in range(len(table_data_cls)):
    bg = '#d5f5e3' if i == 6 else ('#f9f9f9' if i % 2 == 1 else 'white')
    for j in range(len(col_labels_cls)):
        c = tab2[i+1, j]
        c.set_facecolor(bg)
        if i == 6 or (i == 4 and j in [5, 6, 7]):
            c.get_text().set_weight('bold')

plt.title('Tabela 2: Desempenho Detalhado por Classe no Conjunto de Teste Independente (917 Imagens)', 
          fontsize=11.5, fontweight='bold', pad=12)

tbl2_path = PASTA_REL / "Tabela_Visual_Classes.png"
plt.savefig(tbl2_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"Gerado: {tbl2_path}")
