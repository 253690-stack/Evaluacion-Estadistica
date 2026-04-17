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