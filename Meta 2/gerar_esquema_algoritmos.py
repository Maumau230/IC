import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

PASTA_REL = Path("Resultados_Meta2/Relatorios")
PASTA_REL.mkdir(parents=True, exist_ok=True)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=300)

# PSO Diagram
ax1.set_xlim(-1, 9)
ax1.set_ylim(-1, 8)
ax1.axis('off')
ax1.set_title('(A) Dinâmica do Particle Swarm Optimization (PSO)', fontsize=12, fontweight='bold', color='#1f4e78', pad=10)

# Particle position
x0, y0 = 2.0, 2.0
ax1.plot(x0, y0, 'o', markersize=14, color='#2980b9', zorder=5)
ax1.text(x0 - 0.2, y0 - 0.7, 'Posição Atual: x_i(t)', fontsize=9.5, fontweight='bold', color='#1b4f72')

# Velocity components
# Inertia
ax1.annotate('', xy=(3.5, 2.5), xytext=(x0, y0),
             arrowprops=dict(facecolor='#7f8c8d', edgecolor='#7f8c8d', width=1.5, headwidth=6))
ax1.text(2.6, 2.6, 'Inércia (w · v_i)', fontsize=8.5, color='#555555')

# Cognitive (pbest)
px, py = 1.5, 6.0
ax1.plot(px, py, 's', markersize=11, color='#27ae60', zorder=5)
ax1.text(px - 0.3, py + 0.4, 'Melhor Pessoal: pbest_i', fontsize=9, fontweight='bold', color='#196f3d')
ax1.annotate('', xy=(px, py), xytext=(x0, y0),
             arrowprops=dict(facecolor='#27ae60', edgecolor='#27ae60', linestyle='--', width=1.2, headwidth=6))
ax1.text(0.3, 3.8, 'Cognitiva\n(c1·r1·(pbest - x))', fontsize=8.5, color='#196f3d')

# Social (gbest)
gx, gy = 7.0, 5.0
ax1.plot(gx, gy, '*', markersize=18, color='#d35400', zorder=5)
ax1.text(gx - 0.5, gy + 0.5, 'Melhor Global: gbest', fontsize=9.5, fontweight='bold', color='#a04000')
ax1.annotate('', xy=(gx, gy), xytext=(x0, y0),
             arrowprops=dict(facecolor='#d35400', edgecolor='#d35400', linestyle='--', width=1.2, headwidth=6))
ax1.text(4.6, 3.0, 'Social\n(c2·r2·(gbest - x))', fontsize=8.5, color='#a04000')

# Resulting New Position
x_new, y_new = 4.8, 5.2
ax1.plot(x_new, y_new, 'o', markersize=14, color='#8e44ad', zorder=5)
ax1.annotate('', xy=(x_new, y_new), xytext=(x0, y0),
             arrowprops=dict(facecolor='#8e44ad', edgecolor='#8e44ad', width=2.5, headwidth=8))
ax1.text(x_new + 0.2, y_new - 0.4, 'Nova Posição: x_i(t+1)\n(Soma Vetorial com Inércia)', fontsize=9, fontweight='bold', color='#6c3483')


# GWO Diagram
ax2.set_xlim(-1, 9)
ax2.set_ylim(-1, 8)
ax2.axis('off')
ax2.set_title('(B) Dinâmica do Grey Wolf Optimizer (GWO)', fontsize=12, fontweight='bold', color='#1f4e78', pad=10)

# Alpha, Beta, Delta
ax_a, ay_a = 4.0, 6.8
ax2.plot(ax_a, ay_a, '^', markersize=14, color='#c0392b', zorder=5)
ax2.text(ax_a - 0.4, ay_a + 0.4, 'Alfa (α) - 1º Melhor', fontsize=9.5, fontweight='bold', color='#922b21')

ax_b, ay_b = 1.0, 4.5
ax2.plot(ax_b, ay_b, '^', markersize=12, color='#e67e22', zorder=5)
ax2.text(ax_b - 0.8, ay_b - 0.6, 'Beta (β)\n2º Melhor', fontsize=9, fontweight='bold', color='#b9770e')

ax_d, ay_d = 7.0, 4.2
ax2.plot(ax_d, ay_d, '^', markersize=12, color='#f39c12', zorder=5)
ax2.text(ax_d + 0.2, ay_d - 0.5, 'Delta (δ)\n3º Melhor', fontsize=9, fontweight='bold', color='#b7950b')

# Omega Wolf
wx, wy = 4.0, 1.2
ax2.plot(wx, wy, 'o', markersize=12, color='#2c3e50', zorder=5)
ax2.text(wx - 0.6, wy - 0.7, 'Lobo Ómega (ω): x(t)', fontsize=9, fontweight='bold', color='#1a252f')

# Influences
# Towards Alpha
ax2.annotate('', xy=(3.8, 5.0), xytext=(wx, wy),
             arrowprops=dict(facecolor='#c0392b', edgecolor='#c0392b', linestyle=':', width=1.2, headwidth=5))
ax2.text(3.0, 3.2, 'X1 (guia α)', fontsize=8.5, color='#922b21')

# Towards Beta
ax2.annotate('', xy=(2.3, 3.2), xytext=(wx, wy),
             arrowprops=dict(facecolor='#e67e22', edgecolor='#e67e22', linestyle=':', width=1.2, headwidth=5))
ax2.text(1.6, 2.0, 'X2 (guia β)', fontsize=8.5, color='#b9770e')

# Towards Delta
ax2.annotate('', xy=(5.7, 3.0), xytext=(wx, wy),
             arrowprops=dict(facecolor='#f39c12', edgecolor='#f39c12', linestyle=':', width=1.2, headwidth=5))
ax2.text(5.5, 1.8, 'X3 (guia δ)', fontsize=8.5, color='#b7950b')

# New Omega position (average of X1, X2, X3)
ox_new, oy_new = 4.0, 3.8
ax2.plot(ox_new, oy_new, 'o', markersize=14, color='#27ae60', zorder=5)
ax2.annotate('', xy=(ox_new, oy_new), xytext=(wx, wy),
             arrowprops=dict(facecolor='#27ae60', edgecolor='#27ae60', width=2.2, headwidth=7))
ax2.text(ox_new + 0.3, oy_new - 0.3, 'Nova Posição: x(t+1)\n= (X1 + X2 + X3) / 3', fontsize=9, fontweight='bold', color='#196f3d')

plt.tight_layout()
esquema_path = PASTA_REL / "Esquema_PSO_vs_GWO.png"
plt.savefig(esquema_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"Gerado: {esquema_path}")
