import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Configuración de la página
st.set_page_config(page_title="Asistente Estadístico Pro", layout="wide")

st.title("📊 Aplicación de Análisis Estadístico e IA")
st.markdown("---")

# --- MÓDULO 1: CARGA DE DATOS ---
st.sidebar.header("1. Configuración de Datos")
archivo = st.sidebar.file_uploader("Sube tu archivo CSV", type=["csv"])

if archivo:
    df = pd.read_csv(archivo)
    st.success("¡Datos cargados!")
    
    with st.expander("Ver vista previa de los datos"):
        st.dataframe(df.head())

    # Selección de variable
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    variable = st.selectbox("Selecciona la variable para analizar:", num_cols)

    if variable:
        # --- MÓDULO 2: VISUALIZACIÓN DE DISTRIBUCIONES ---
        st.header(f"📈 Análisis de Distribución: {variable}")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("Histograma y KDE")
            fig, ax = plt.subplots()
            sns.histplot(df[variable], kde=True, ax=ax, color="skyblue")
            st.pyplot(fig)
            
        with col2:
            st.subheader("Boxplot (Outliers)")
            fig, ax = plt.subplots()
            sns.boxplot(y=df[variable], ax=ax, color="lightcoral")
            st.pyplot(fig)

        with col3:
            # Cálculos básicos para el análisis
            media = df[variable].mean()
            mediana = df[variable].median()
            skewness = df[variable].skew()
            
            st.write(f"**Media:** {media:.2f}")
            st.write(f"**Mediana:** {mediana:.2f}")
            st.write(f"**Sesgo:** {skewness:.2f}")
            
            # Respuesta a las preguntas obligatorias
            st.info("**Interpretación rápida:**")
            if abs(skewness) < 0.5:
                st.write("- La distribución parece **Simétrica (Normal)**.")
            else:
                st.write(f"- Hay un sesgo {'derecho' if skewness > 0 else 'izquierdo'}.")
                
            # Detección simple de outliers
            q1 = df[variable].quantile(0.25)
            q3 = df[variable].quantile(0.75)
            iqr = q3 - q1
            outliers = df[(df[variable] < (q1 - 1.5 * iqr)) | (df[variable] > (q3 + 1.5 * iqr))]
            st.write(f"- Se detectaron **{len(outliers)}** posibles outliers.")

            # --- MÓDULO 3: PRUEBAS DE HIPÓTESIS (Z-TEST) ---
        st.markdown("---")
        st.header("⚖️ Prueba de Hipótesis (Z-Test)")
        st.write("Nota: Se asume varianza poblacional conocida y muestra grande (n >= 30).")

        col_p1, col_p2 = st.columns(2)

        with col_p1:
            mu0 = st.number_input("Hipótesis Nula (H0: μ = )", value=float(df[variable].mean()))
            tipo_prueba = st.selectbox("Tipo de Hipótesis Alternativa (H1)", 
                                    ["Bilateral (μ ≠ μ0)", "Cola Izquierda (μ < μ0)", "Cola Derecha (μ > μ0)"])
            
        with col_p2:
            sigma_pob = st.number_input("Desviación Estándar Poblacional (σ) conocida", value=1.0, min_value=0.01)
            alpha = st.slider("Nivel de significancia (α)", 0.01, 0.10, 0.05)

        # Cálculos de la prueba Z
        x_bar = df[variable].mean()
        n = len(df[variable])
        z_stat = (x_bar - mu0) / (sigma_pob / np.sqrt(n))
        
        # Cálculo de P-Value y Valores Críticos
        if tipo_prueba == "Bilateral (μ ≠ μ0)":
            p_val = 2 * (1 - stats.norm.cdf(abs(z_stat)))
            z_critico = stats.norm.ppf(1 - alpha/2)
            decision = "Rechazar H0" if abs(z_stat) > z_critico else "No Rechazar H0"
        elif tipo_prueba == "Cola Izquierda (μ < μ0)":
            p_val = stats.norm.cdf(z_stat)
            z_critico = stats.norm.ppf(alpha)
            decision = "Rechazar H0" if z_stat < z_critico else "No Rechazar H0"
        else: # Cola Derecha
            p_val = 1 - stats.norm.cdf(z_stat)
            z_critico = stats.norm.ppf(1 - alpha)
            decision = "Rechazar H0" if z_stat > z_critico else "No Rechazar H0"

        st.subheader("Resultados de la Prueba")
        res1, res2, res3 = st.columns(3)
        res1.metric("Estadístico Z", f"{z_stat:.4f}")
        res2.metric("P-Value", f"{p_val:.4f}")
        res3.metric("Decisión", decision)