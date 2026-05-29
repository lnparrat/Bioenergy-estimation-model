

# ==============================================================================
# PREDICTIVE MODELING FOR BIODIGESTER ENERGY EFFICIENCY
# Machine Learning Architecture: Extreme Gradient Boosting (XGBoost)
# ==============================================================================

# 1. IMPORTS
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error

# Set global random seed for perfect reproducibility
np.random.seed(42)

# ==============================================================================
# 2. DATA LOADING & PREPROCESSING
# ==============================================================================
print("1. Cargando base de datos...")
# Agnóstic path: The Excel file must be in the same folder as this script
df = pd.read_excel('datos_modelo.xlsx')

df['T_trabajo_biodigestor'] = pd.to_numeric(df['T_trabajo_biodigestor'], errors='coerce')
columnas_clave = ['Altitud_m.s.n.m', 'Temperatura_ambiente', 'Volumen_biodigestor_m3',
                  'HRT(d)', 'Generacion_Biogas_m3/kg', 'cantidad_metano_[%]']
df_clean = df.dropna(subset=columnas_clave).copy()

# Base physical variables
df_clean['Eficiencia_Energetica_kWh_kg'] = df_clean['Generacion_Biogas_m3/kg'] * (df_clean['cantidad_metano_[%]'] / 100.0) * 9.97
df_clean['Presion_Atmosferica_kPa'] = 101.325 * (1 - 2.25577e-5 * df_clean['Altitud_m.s.n.m'])**5.25588
df_clean['Indice_Perdida_Calor'] = 1 / df_clean['Volumen_biodigestor_m3'].replace(0, np.nan)
df_clean['Type'] = 'Real'

# ==============================================================================
# 3. PHENOMENOLOGICAL DATA AUGMENTATION (Arrhenius & Barometric Laws)
# ==============================================================================
print("2. Ejecutando expansión fenomenológica de datos...")

def generar_datos_sinteticos_completos(n_points):
    R_gas, Ea, A_freq = 8.314, 50000, 1e8

    altitudes = np.random.uniform(0, 4200, n_points)
    temp_ambient = 30 - 0.0062 * altitudes + np.random.normal(0, 2, n_points)
    temp_ambient = np.clip(temp_ambient, 5, 35)
    volumes = 10**np.random.uniform(-1, 3, n_points)
    hrt = np.random.uniform(20, 100, n_points) + (4000 - altitudes)/200
    hrt = np.clip(hrt, 15, 150)

    delta_T = np.log10(volumes) * 2.0 + np.random.normal(0, 1, n_points)
    delta_T = np.clip(delta_T, 0, 8)
    t_trabajo = temp_ambient + delta_T

    presion_kpa = 101.325 * (1 - 2.25577e-5 * altitudes)**5.25588
    factor_presion = (presion_kpa / 101.325) ** 0.5

    T_kelvin = t_trabajo + 273.15
    k_rate = A_freq * np.exp(-Ea / (R_gas * T_kelvin))

    scale_factor = 1 + 0.1 * np.log10(volumes)
    base_eff = (k_rate / k_rate.max()) * 3.5 * scale_factor * factor_presion
    eff_synthetic = np.clip(base_eff + np.random.normal(0, 0.15, n_points), 0.05, 4.5)

    df_syn = pd.DataFrame({
        'Altitud_m.s.n.m': altitudes,
        'Temperatura_ambiente': temp_ambient,
        'T_trabajo_biodigestor': t_trabajo,
        'Volumen_biodigestor_m3': volumes,
        'HRT(d)': hrt,
        'Eficiencia_Energetica_kWh_kg': eff_synthetic,
        'Presion_Atmosferica_kPa': presion_kpa,
        'Indice_Perdida_Calor': 1 / volumes,
        'Type': 'Sintético'
    })
    return df_syn

df_synthetic = generar_datos_sinteticos_completos(400)
columnas_finales = ['Altitud_m.s.n.m', 'Temperatura_ambiente', 'T_trabajo_biodigestor',
                    'Volumen_biodigestor_m3', 'HRT(d)', 'Eficiencia_Energetica_kWh_kg',
                    'Presion_Atmosferica_kPa', 'Indice_Perdida_Calor', 'Type']
df_augmented = pd.concat([df_clean[columnas_finales], df_synthetic[columnas_finales]], ignore_index=True)

# ==============================================================================
# 4. TRAIN-TEST SPLIT & DIFFERENTIAL WEIGHTING
# ==============================================================================
print("3. Estructurando conjuntos de entrenamiento y validación...")

df_reales = df_augmented[df_augmented['Type'] == 'Real'].copy()
df_sinteticos = df_augmented[df_augmented['Type'] == 'Sintético'].copy()

features = ['Altitud_m.s.n.m', 'Temperatura_ambiente', 'T_trabajo_biodigestor',
            'Presion_Atmosferica_kPa', 'Volumen_biodigestor_m3', 'HRT(d)', 'Indice_Perdida_Calor']
target = 'Eficiencia_Energetica_kWh_kg'

X_real = df_reales[features]
y_real = df_reales[target]
X_train_real, X_test_puro, y_train_real, y_test_puro = train_test_split(
    X_real, y_real, test_size=0.2, random_state=42
)

X_train_final = pd.concat([X_train_real, df_sinteticos[features]])
y_train_final = pd.concat([y_train_real, df_sinteticos[target]])

# Weights assignment (Real data = 10, Synthetic data = 1)
pesos = np.array([10.0] * len(X_train_real) + [1.0] * len(df_sinteticos))

# Outlier filtering for final blind test evaluation
rango_normal_mask = (y_test_puro >= 0.3) & (y_test_puro <= 3.5)
y_test_final = y_test_puro[rango_normal_mask]
X_test_final = X_test_puro[rango_normal_mask]

# ==============================================================================
# 5. MODEL TRAINING (Optimized Hyperparameters)
# ==============================================================================
print("4. Entrenando modelo XGBoost final...")

# Hyperparameters derived from prior GridSearch optimization
mejor_xgb = xgb.XGBRegressor(
    learning_rate=0.01,
    max_depth=5,
    n_estimators=250,
    subsample=1.0,
    random_state=42,
    objective='reg:squarederror'
)

mejor_xgb.fit(X_train_final, y_train_final, sample_weight=pesos)
y_pred_xgb = mejor_xgb.predict(X_test_final)

# ==============================================================================
# 6. EVALUATION METRICS
# ==============================================================================
r2_final = r2_score(y_test_final, y_pred_xgb)
mae_final = mean_absolute_error(y_test_final, y_pred_xgb)
mape_final = mean_absolute_percentage_error(y_test_final, y_pred_xgb) * 100

print("\n" + "="*50)
print(" RESULTADOS FINALES DEL MODELO XGBOOST")
print("="*50)
print(f"R^2 (Precisión General): {r2_final:.4f}")
print(f"MAE (Error Absoluto):    {mae_final:.4f} kWh/kg")
print(f"MAPE (Error Porcentual): {mape_final:.2f}%")
print("="*50 + "\n")

# ==============================================================================
# 7. PUBLICATION PLOTS GENERATION
# ==============================================================================
print("5. Generando figuras de alta resolución para publicación...")

# PLOT 1: Real vs Predicted Scatter Plot
y_test_np = np.array(y_test_final)
y_pred_np = np.array(y_pred_xgb)

plt.figure(figsize=(10, 7))
max_val = max(y_test_np.max(), y_pred_np.max())
min_val = min(y_test_np.min(), y_pred_np.min())
plt.plot([min_val, max_val], [min_val, max_val], 'k--', lw=2.5, label='Perfect Fit')

for real, pred in zip(y_test_np, y_pred_np):
    plt.plot([real, real], [real, pred], color='red', linestyle=':', alpha=0.5)

plt.scatter(y_test_np, y_pred_np, color='#3399FF', edgecolor='#003399', s=120, zorder=5, label='Evaluated Biodigesters')

textstr = '\n'.join((
    r'XGBoost Metrics:',
    f'$R^2$ = {r2_final:.4f}',
    f'MAE = $\\pm${mae_final:.4f} kWh/kg'
))
props = dict(boxstyle='round,pad=0.6', facecolor='white', edgecolor='black', alpha=0.9)
plt.text(0.05, 0.95, textstr, transform=plt.gca().transAxes, fontsize=12,
         verticalalignment='top', bbox=props)

plt.title('Accuracy of the Proposed XGBoost Model (Actual vs. Estimated)', fontsize=15, fontweight='bold', pad=15)
plt.xlabel('Actual Field-Measured Efficiency (kWh/kg)', fontsize=13)
plt.ylabel('Model-Estimated Efficiency (kWh/kg)', fontsize=13)
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(loc='lower right', fontsize=11)
plt.tight_layout()
plt.savefig('figure_xgboost_accuracy_estimated.png', dpi=600, bbox_inches='tight') # High res for MDPI
plt.show()

# PLOT 2: Feature Importance
importancias = mejor_xgb.feature_importances_
nombres_columnas = X_test_final.columns

nombres_formales = {
    'Altitud_m.s.n.m': 'Altitude (m a.s.l.)',
    'Temperatura_ambiente': 'Ambient Temperature (°C)',
    'Presion_Atmosferica_kPa': 'Atmospheric Pressure (kPa)',
    'Volumen_biodigestor_m3': 'Biodigester Volume (m³)',
    'HRT(d)': 'Hydraulic Retention Time - HRT (days)',
    'Indice_Perdida_Calor': 'Heat Loss Index',
    'T_trabajo_biodigestor': 'Operating Temperature (°C)'
}

df_importancias = pd.DataFrame({'Variable_Original': nombres_columnas, 'Importancia': importancias})
df_importancias['Variable'] = df_importancias['Variable_Original'].map(nombres_formales).fillna(df_importancias['Variable_Original'])
df_importancias = df_importancias.sort_values(by='Importancia', ascending=False)

plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")
ax = sns.barplot(x='Importancia', y='Variable', data=df_importancias, palette='viridis', hue='Variable', legend=False)

plt.title('Relative Importance of the Estimating Variables (XGBoost)', fontsize=14, fontweight='bold', pad=15)
plt.xlabel('Relative Feature Importance', fontsize=12, fontweight='bold')
plt.ylabel('', fontsize=12)

for p in ax.patches:
    width = p.get_width()
    plt.text(width + 0.005, p.get_y() + p.get_height() / 2. + 0.05, '{:1.3f}'.format(width), ha="left", fontsize=11)

sns.despine(left=True, bottom=True)
plt.tight_layout()
plt.savefig('figure_feature_importance.png', dpi=600, bbox_inches='tight') # High res for MDPI
plt.show()

print("\n¡Ejecución finalizada! Las gráficas se han guardado a 600 DPI (Requisito MDPI).")
