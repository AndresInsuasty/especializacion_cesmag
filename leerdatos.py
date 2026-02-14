import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (15, 12)

# Read the CSV file
df = pd.read_csv('datos_sinteticos.csv')

# Display basic information
print("Shape of the dataset:")
print(df.shape)
print("\n" + "="*50 + "\n")

# Show first rows
print("First 5 rows:")
print(df.head())
print("\n" + "="*50 + "\n")

# Show data types
print("Data types:")
print(df.dtypes)
print("\n" + "="*50 + "\n")

# Statistical summary
print("Statistical summary:")
print(df.describe())
print("\n" + "="*50 + "\n")

# Check for missing values
print("Missing values:")
print(df.isnull().sum())
print("\n" + "="*50 + "\n")

# Show column names
print("Columns:")
print(df.columns.tolist())

# ============================================
# GRÁFICAS DEL ANÁLISIS
# ============================================

# Select numeric columns for visualization
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

# 1. Distribución de variables numéricas (Histogramas)
print("\nGenerando gráficas...")
fig1, axes = plt.subplots(4, 4, figsize=(16, 12))
fig1.suptitle('Distribución de Variables Numéricas', fontsize=16, fontweight='bold')
axes = axes.flatten()

for idx, col in enumerate(numeric_cols):
    axes[idx].hist(df[col].dropna(), bins=30, color='steelblue', edgecolor='black', alpha=0.7)
    axes[idx].set_title(col, fontweight='bold')
    axes[idx].set_xlabel('Valor')
    axes[idx].set_ylabel('Frecuencia')
    axes[idx].grid(True, alpha=0.3)

# Hide empty subplots
for idx in range(len(numeric_cols), len(axes)):
    axes[idx].set_visible(False)

plt.tight_layout()
plt.savefig('01_distribucion_variables.png', dpi=300, bbox_inches='tight')
print("✓ Gráfica guardada: 01_distribucion_variables.png")

# 2. Matriz de correlación
fig2, ax = plt.subplots(figsize=(12, 10))
correlation_matrix = df[numeric_cols].corr()
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0, 
            square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax)
ax.set_title('Matriz de Correlación', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('02_matriz_correlacion.png', dpi=300, bbox_inches='tight')
print("✓ Gráfica guardada: 02_matriz_correlacion.png")

# 3. Boxplots para identificar outliers
fig3, axes = plt.subplots(4, 4, figsize=(16, 12))
fig3.suptitle('Boxplots - Detección de Outliers', fontsize=16, fontweight='bold')
axes = axes.flatten()

for idx, col in enumerate(numeric_cols):
    axes[idx].boxplot(df[col].dropna(), vert=True)
    axes[idx].set_title(col, fontweight='bold')
    axes[idx].set_ylabel('Valor')
    axes[idx].grid(True, alpha=0.3)

for idx in range(len(numeric_cols), len(axes)):
    axes[idx].set_visible(False)

plt.tight_layout()
plt.savefig('03_boxplots.png', dpi=300, bbox_inches='tight')
print("✓ Gráfica guardada: 03_boxplots.png")

# 4. Análisis por Plataforma
fig4, axes = plt.subplots(2, 2, figsize=(14, 10))
fig4.suptitle('Análisis por Plataforma', fontsize=16, fontweight='bold')

plataforma_presupuesto = df.groupby('plataforma')['presupuesto_diario'].sum().sort_values(ascending=False)
axes[0, 0].bar(plataforma_presupuesto.index, plataforma_presupuesto.values, color='steelblue', edgecolor='black')
axes[0, 0].set_title('Presupuesto Total por Plataforma', fontweight='bold')
axes[0, 0].set_ylabel('Presupuesto ($)')
axes[0, 0].tick_params(axis='x', rotation=45)
axes[0, 0].grid(True, alpha=0.3, axis='y')

plataforma_conversiones = df.groupby('plataforma')['conversiones'].sum().sort_values(ascending=False)
axes[0, 1].bar(plataforma_conversiones.index, plataforma_conversiones.values, color='seagreen', edgecolor='black')
axes[0, 1].set_title('Conversiones Totales por Plataforma', fontweight='bold')
axes[0, 1].set_ylabel('Conversiones')
axes[0, 1].tick_params(axis='x', rotation=45)
axes[0, 1].grid(True, alpha=0.3, axis='y')

plataforma_revenue = df.groupby('plataforma')['revenue_generado'].sum().sort_values(ascending=False)
axes[1, 0].bar(plataforma_revenue.index, plataforma_revenue.values, color='orange', edgecolor='black')
axes[1, 0].set_title('Revenue Generado por Plataforma', fontweight='bold')
axes[1, 0].set_ylabel('Revenue ($)')
axes[1, 0].tick_params(axis='x', rotation=45)
axes[1, 0].grid(True, alpha=0.3, axis='y')

plataforma_roas = df.groupby('plataforma')['roas'].mean().sort_values(ascending=False)
axes[1, 1].bar(plataforma_roas.index, plataforma_roas.values, color='purple', edgecolor='black')
axes[1, 1].set_title('ROAS Promedio por Plataforma', fontweight='bold')
axes[1, 1].set_ylabel('ROAS')
axes[1, 1].tick_params(axis='x', rotation=45)
axes[1, 1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('04_analisis_plataforma.png', dpi=300, bbox_inches='tight')
print("✓ Gráfica guardada: 04_analisis_plataforma.png")

# 5. Análisis por Tipo de Campaña
fig5, axes = plt.subplots(2, 2, figsize=(14, 10))
fig5.suptitle('Análisis por Tipo de Campaña', fontsize=16, fontweight='bold')

tipo_presupuesto = df.groupby('tipo_campana')['presupuesto_diario'].sum().sort_values(ascending=False)
axes[0, 0].barh(tipo_presupuesto.index, tipo_presupuesto.values, color='steelblue', edgecolor='black')
axes[0, 0].set_title('Presupuesto Total por Tipo de Campaña', fontweight='bold')
axes[0, 0].set_xlabel('Presupuesto ($)')
axes[0, 0].grid(True, alpha=0.3, axis='x')

tipo_conversiones = df.groupby('tipo_campana')['conversiones'].sum().sort_values(ascending=False)
axes[0, 1].barh(tipo_conversiones.index, tipo_conversiones.values, color='seagreen', edgecolor='black')
axes[0, 1].set_title('Conversiones Totales por Tipo de Campaña', fontweight='bold')
axes[0, 1].set_xlabel('Conversiones')
axes[0, 1].grid(True, alpha=0.3, axis='x')

tipo_revenue = df.groupby('tipo_campana')['revenue_generado'].sum().sort_values(ascending=False)
axes[1, 0].barh(tipo_revenue.index, tipo_revenue.values, color='orange', edgecolor='black')
axes[1, 0].set_title('Revenue Generado por Tipo de Campaña', fontweight='bold')
axes[1, 0].set_xlabel('Revenue ($)')
axes[1, 0].grid(True, alpha=0.3, axis='x')

tipo_roas = df.groupby('tipo_campana')['roas'].mean().sort_values(ascending=False)
axes[1, 1].barh(tipo_roas.index, tipo_roas.values, color='purple', edgecolor='black')
axes[1, 1].set_title('ROAS Promedio por Tipo de Campaña', fontweight='bold')
axes[1, 1].set_xlabel('ROAS')
axes[1, 1].grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('05_analisis_tipo_campana.png', dpi=300, bbox_inches='tight')
print("✓ Gráfica guardada: 05_analisis_tipo_campana.png")

# 6. Relaciones entre variables clave
fig6, axes = plt.subplots(2, 2, figsize=(14, 10))
fig6.suptitle('Relaciones entre Variables Clave', fontsize=16, fontweight='bold')

axes[0, 0].scatter(df['presupuesto_diario'], df['conversiones'], alpha=0.6, color='steelblue', edgecolor='black')
axes[0, 0].set_title('Presupuesto vs Conversiones', fontweight='bold')
axes[0, 0].set_xlabel('Presupuesto Diario ($)')
axes[0, 0].set_ylabel('Conversiones')
axes[0, 0].grid(True, alpha=0.3)

axes[0, 1].scatter(df['impresiones'], df['clicks'], alpha=0.6, color='seagreen', edgecolor='black')
axes[0, 1].set_title('Impresiones vs Clicks', fontweight='bold')
axes[0, 1].set_xlabel('Impresiones')
axes[0, 1].set_ylabel('Clicks')
axes[0, 1].grid(True, alpha=0.3)

axes[1, 0].scatter(df['cpc'], df['conversion_rate'], alpha=0.6, color='orange', edgecolor='black')
axes[1, 0].set_title('Costo por Click vs Tasa de Conversión', fontweight='bold')
axes[1, 0].set_xlabel('CPC ($)')
axes[1, 0].set_ylabel('Tasa de Conversión (%)')
axes[1, 0].grid(True, alpha=0.3)

axes[1, 1].scatter(df['cpa'], df['roas'], alpha=0.6, color='purple', edgecolor='black')
axes[1, 1].set_title('Costo por Adquisición vs ROAS', fontweight='bold')
axes[1, 1].set_xlabel('CPA ($)')
axes[1, 1].set_ylabel('ROAS')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('06_relaciones_variables.png', dpi=300, bbox_inches='tight')
print("✓ Gráfica guardada: 06_relaciones_variables.png")

# 7. Análisis por Audiencia Objetivo
fig7, axes = plt.subplots(1, 2, figsize=(14, 6))
fig7.suptitle('Análisis por Audiencia Objetivo', fontsize=16, fontweight='bold')

audiencia_conversiones = df.groupby('audiencia_objetivo')['conversiones'].sum().sort_values(ascending=False)
axes[0].barh(audiencia_conversiones.index, audiencia_conversiones.values, color='teal', edgecolor='black')
axes[0].set_title('Conversiones por Audiencia Objetivo', fontweight='bold')
axes[0].set_xlabel('Conversiones')
axes[0].grid(True, alpha=0.3, axis='x')

audiencia_roas = df.groupby('audiencia_objetivo')['roas'].mean().sort_values(ascending=False)
axes[1].barh(audiencia_roas.index, audiencia_roas.values, color='coral', edgecolor='black')
axes[1].set_title('ROAS Promedio por Audiencia Objetivo', fontweight='bold')
axes[1].set_xlabel('ROAS')
axes[1].grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('07_analisis_audiencia.png', dpi=300, bbox_inches='tight')
print("✓ Gráfica guardada: 07_analisis_audiencia.png")

print("\n" + "="*50)
print("¡Todas las gráficas han sido generadas exitosamente!")
print("="*50)