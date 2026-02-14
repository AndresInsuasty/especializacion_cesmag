import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec

# Set style for better-looking plots
sns.set_style("whitegrid")

# Read the CSV file
df = pd.read_csv('datos_sinteticos.csv')

# Create a large figure with multiple sections
fig = plt.figure(figsize=(24, 18))
fig.suptitle('ANÁLISIS COMPLETO DE CAMPAÑAS DE MARKETING', 
             fontsize=28, fontweight='bold', y=0.98)

# Create a grid layout
gs = GridSpec(4, 4, figure=fig, hspace=0.4, wspace=0.3, 
              top=0.96, bottom=0.05, left=0.05, right=0.98)

# Color palettes
colors_platform = sns.color_palette("husl", len(df['plataforma'].unique()))
colors_type = sns.color_palette("Set2", len(df['tipo_campana'].unique()))

# =====================================================
# FILA 1: DISTRIBUCIONES Y ESTADÍSTICAS
# =====================================================

# 1.1 - Distribución de Presupuesto
ax1 = fig.add_subplot(gs[0, 0])
ax1.hist(df['presupuesto_diario'], bins=8, color='steelblue', edgecolor='black', alpha=0.7)
ax1.set_title('Distribución de Presupuesto Diario', fontweight='bold', fontsize=11)
ax1.set_xlabel('Presupuesto ($)')
ax1.set_ylabel('Frecuencia')
ax1.grid(True, alpha=0.3)

# 1.2 - Distribución de Conversiones
ax2 = fig.add_subplot(gs[0, 1])
ax2.hist(df['conversiones'], bins=8, color='seagreen', edgecolor='black', alpha=0.7)
ax2.set_title('Distribución de Conversiones', fontweight='bold', fontsize=11)
ax2.set_xlabel('Conversiones')
ax2.set_ylabel('Frecuencia')
ax2.grid(True, alpha=0.3)

# 1.3 - Distribución de ROAS
ax3 = fig.add_subplot(gs[0, 2])
ax3.hist(df['roas'], bins=8, color='orange', edgecolor='black', alpha=0.7)
ax3.set_title('Distribución de ROAS', fontweight='bold', fontsize=11)
ax3.set_xlabel('ROAS')
ax3.set_ylabel('Frecuencia')
ax3.grid(True, alpha=0.3)

# 1.4 - KPIs Principales (Tabla)
ax4 = fig.add_subplot(gs[0, 3])
ax4.axis('tight')
ax4.axis('off')

kpis_data = [
    ['Métrica', 'Valor'],
    ['Total Presupuesto', f'${df["presupuesto_diario"].sum():.2f}'],
    ['Total Conversiones', f'{df["conversiones"].sum()}'],
    ['Revenue Total', f'${df["revenue_generado"].sum():.2f}'],
    ['ROAS Promedio', f'{df["roas"].mean():.2f}'],
    ['CTR Promedio', f'{df["ctr"].mean():.2f}%'],
    ['CPC Promedio', f'${df["cpc"].mean():.2f}'],
]

table = ax4.table(cellText=kpis_data, cellLoc='center', loc='center',
                  colWidths=[0.5, 0.5])
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 2.5)

# Estilo de la tabla
for i in range(len(kpis_data)):
    for j in range(2):
        cell = table[(i, j)]
        if i == 0:
            cell.set_facecolor('#4472C4')
            cell.set_text_props(weight='bold', color='white')
        else:
            cell.set_facecolor('#E7E6E6' if i % 2 == 0 else 'white')

ax4.set_title('KPIs Principales', fontweight='bold', fontsize=11, pad=20)

# =====================================================
# FILA 2: ANÁLISIS POR CATEGORÍAS
# =====================================================

# 2.1 - Presupuesto por Plataforma (Pie)
ax5 = fig.add_subplot(gs[1, 0])
plataforma_presupuesto = df.groupby('plataforma')['presupuesto_diario'].sum()
colors = sns.color_palette("Set2", len(plataforma_presupuesto))
wedges, texts, autotexts = ax5.pie(plataforma_presupuesto.values, 
                                     labels=plataforma_presupuesto.index,
                                     autopct='%1.1f%%', colors=colors,
                                     startangle=90)
ax5.set_title('Presupuesto por Plataforma', fontweight='bold', fontsize=11)
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')
    autotext.set_fontsize(9)

# 2.2 - Conversiones por Plataforma (Bar)
ax6 = fig.add_subplot(gs[1, 1])
plataforma_conv = df.groupby('plataforma')['conversiones'].sum().sort_values(ascending=False)
bars = ax6.bar(range(len(plataforma_conv)), plataforma_conv.values, color=colors_platform, edgecolor='black')
ax6.set_xticks(range(len(plataforma_conv)))
ax6.set_xticklabels(plataforma_conv.index, rotation=45, ha='right', fontsize=9)
ax6.set_title('Conversiones por Plataforma', fontweight='bold', fontsize=11)
ax6.set_ylabel('Conversiones')
ax6.grid(True, alpha=0.3, axis='y')
for bar in bars:
    height = bar.get_height()
    ax6.text(bar.get_x() + bar.get_width()/2., height,
            f'{int(height)}', ha='center', va='bottom', fontsize=9)

# 2.3 - Revenue por Tipo de Campaña
ax7 = fig.add_subplot(gs[1, 2])
tipo_revenue = df.groupby('tipo_campana')['revenue_generado'].sum().sort_values(ascending=False)
bars = ax7.barh(tipo_revenue.index, tipo_revenue.values, color=colors_type, edgecolor='black')
ax7.set_title('Revenue por Tipo de Campaña', fontweight='bold', fontsize=11)
ax7.set_xlabel('Revenue ($)')
ax7.grid(True, alpha=0.3, axis='x')
for i, bar in enumerate(bars):
    width = bar.get_width()
    ax7.text(width, bar.get_y() + bar.get_height()/2.,
            f' ${width:.0f}', ha='left', va='center', fontsize=9)

# 2.4 - ROAS por Plataforma (Comparativa)
ax8 = fig.add_subplot(gs[1, 3])
plataforma_roas = df.groupby('plataforma')['roas'].mean().sort_values(ascending=False)
bars = ax8.bar(range(len(plataforma_roas)), plataforma_roas.values, color=sns.color_palette("coolwarm", len(plataforma_roas)), edgecolor='black')
ax8.set_xticks(range(len(plataforma_roas)))
ax8.set_xticklabels(plataforma_roas.index, rotation=45, ha='right', fontsize=9)
ax8.set_title('ROAS Promedio por Plataforma', fontweight='bold', fontsize=11)
ax8.set_ylabel('ROAS')
ax8.grid(True, alpha=0.3, axis='y')
for bar in bars:
    height = bar.get_height()
    ax8.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.2f}', ha='center', va='bottom', fontsize=9)

# =====================================================
# FILA 3: RELACIONES Y CORRELACIONES
# =====================================================

# 3.1 - Presupuesto vs Conversiones (Scatter)
ax9 = fig.add_subplot(gs[2, 0])
scatter1 = ax9.scatter(df['presupuesto_diario'], df['conversiones'], 
                       c=df['roas'], cmap='viridis', s=200, alpha=0.6, edgecolor='black')
ax9.set_title('Presupuesto vs Conversiones', fontweight='bold', fontsize=11)
ax9.set_xlabel('Presupuesto Diario ($)')
ax9.set_ylabel('Conversiones')
ax9.grid(True, alpha=0.3)
cbar1 = plt.colorbar(scatter1, ax=ax9)
cbar1.set_label('ROAS', fontsize=9)

# 3.2 - Impresiones vs Revenue (Scatter)
ax10 = fig.add_subplot(gs[2, 1])
scatter2 = ax10.scatter(df['impresiones'], df['revenue_generado'], 
                        c=df['conversion_rate'], cmap='plasma', s=200, alpha=0.6, edgecolor='black')
ax10.set_title('Impresiones vs Revenue', fontweight='bold', fontsize=11)
ax10.set_xlabel('Impresiones')
ax10.set_ylabel('Revenue ($)')
ax10.grid(True, alpha=0.3)
cbar2 = plt.colorbar(scatter2, ax=ax10)
cbar2.set_label('Conv. Rate (%)', fontsize=9)

# 3.3 - CTR vs Conversion Rate (Scatter)
ax11 = fig.add_subplot(gs[2, 2])
scatter3 = ax11.scatter(df['ctr'], df['conversion_rate'], 
                        c=df['cpc'], cmap='RdYlGn_r', s=200, alpha=0.6, edgecolor='black')
ax11.set_title('CTR vs Tasa Conversión', fontweight='bold', fontsize=11)
ax11.set_xlabel('CTR (%)')
ax11.set_ylabel('Conversion Rate (%)')
ax11.grid(True, alpha=0.3)
cbar3 = plt.colorbar(scatter3, ax=ax11)
cbar3.set_label('CPC ($)', fontsize=9)

# 3.4 - CPA vs ROAS (Scatter)
ax12 = fig.add_subplot(gs[2, 3])
scatter4 = ax12.scatter(df['cpa'], df['roas'], 
                        c=df['presupuesto_diario'], cmap='Blues', s=200, alpha=0.6, edgecolor='black')
ax12.set_title('CPA vs ROAS', fontweight='bold', fontsize=11)
ax12.set_xlabel('CPA ($)')
ax12.set_ylabel('ROAS')
ax12.grid(True, alpha=0.3)
cbar4 = plt.colorbar(scatter4, ax=ax12)
cbar4.set_label('Presupuesto ($)', fontsize=9)

# =====================================================
# FILA 4: ANÁLISIS AVANZADO Y MATRIZ DE CORRELACIÓN
# =====================================================

# 4.1, 4.2 - Matriz de Correlación (Grande)
ax13 = fig.add_subplot(gs[3, :2])
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
correlation_matrix = df[numeric_cols].corr()
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0, 
            square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax13, 
            annot_kws={'fontsize': 8})
ax13.set_title('Matriz de Correlación entre Variables', fontweight='bold', fontsize=11)

# 4.3, 4.4 - Top 5 Campañas por ROAS
ax14 = fig.add_subplot(gs[3, 2:])
top_campaigns = df.nlargest(5, 'roas')[['campana_id', 'roas', 'plataforma']].copy()
top_campaigns['campana_corta'] = top_campaigns['campana_id'].str.replace('CAMP-', '')

colors_top = [colors_platform[list(df['plataforma'].unique()).index(p)] for p in top_campaigns['plataforma']]
bars = ax14.barh(range(len(top_campaigns)), top_campaigns['roas'].values, color=colors_top, edgecolor='black')
ax14.set_yticks(range(len(top_campaigns)))
ax14.set_yticklabels(top_campaigns['campana_corta'].values, fontsize=10)
ax14.set_title('Top 5 Campañas por ROAS', fontweight='bold', fontsize=11)
ax14.set_xlabel('ROAS')
ax14.grid(True, alpha=0.3, axis='x')
for i, bar in enumerate(bars):
    width = bar.get_width()
    ax14.text(width, bar.get_y() + bar.get_height()/2.,
             f' {width:.2f}', ha='left', va='center', fontsize=10, fontweight='bold')

# Save the figure
plt.savefig('analisis_visual_completo.png', dpi=300, bbox_inches='tight', facecolor='white')
print("✓ Imagen consolidada guardada: analisis_visual_completo.png")
print(f"Tamaño de imagen generada: 24x18 pulgadas en 300 DPI")
print(f"\nLa imagen contiene:")
print("  • Distribuciones de variables clave")
print("  • KPIs principales en tabla")
print("  • Análisis por plataformas y tipos de campaña")
print("  • Gráficos de dispersión con relaciones multivariables")
print("  • Matriz de correlación completa")
print("  • Top 5 campañas por rendimiento (ROAS)")
