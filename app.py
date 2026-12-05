import streamlit as st
import pandas as pd
import joblib
import os

# 1. Configuración de la página
st.set_page_config(
    page_title="Predicción de Consumo de Combustible",
    page_icon="🚗",
    layout="centered"
)

# 2. Ruta estrictamente local del pipeline serializado
pipeline_path = "./processed_data/pipeline_completo_lr.joblib"

# Función para cargar el modelo de manera eficiente
@st.cache_resource
def cargar_modelo():
    if os.path.exists(pipeline_path):
        return joblib.load(pipeline_path)
    else:
        return None

pipeline = cargar_modelo()

# 3. Interfaz de Usuario
st.title("🚗 Predicción de Rendimiento de Combustible (MPG)")
st.write("""
Esta aplicación utiliza un modelo de **Regresión Lineal** optimizado para predecir el rendimiento de
combustible de un vehículo en millas por galón (MPG) basado en sus especificaciones técnicas.
""")

if pipeline is None:
    st.error(f"❌ No se pudo encontrar el pipeline en la ruta local: {pipeline_path}. Por favor, asegúrate de haber ejecutado la celda anterior para generar los archivos de forma local.")
else:
    st.sidebar.header("Características del Vehículo")

    # Entradas del usuario
    cilindros = st.sidebar.selectbox("Número de Cilindros", [3, 4, 5, 6, 8], index=1)
    peso = st.sidebar.slider("Peso del Vehículo (lbs)", min_value=1500, max_value=5200, value=3000, step=50)
    aceleracion = st.sidebar.slider("Aceleración (0 a 60 mph en segundos)", min_value=8.0, max_value=25.0, value=15.5, step=0.1)
    origen = st.sidebar.selectbox("Origen del Vehículo", ["usa", "japan", "europe"])

    # Crear DataFrame con la estructura idéntica a X_train para que el Pipeline lo procese sin problemas
    input_data = pd.DataFrame({
        'cilindros': [cilindros],
        'peso': [peso],
        'aceleracion': [aceleracion],
        'origen': [origen]
    })

    st.subheader("Datos de Entrada del Vehículo")
    st.write(input_data)

    # Realizar la predicción al hacer clic en el botón
    if st.button("Calcular Rendimiento (MPG)"):
        try:
            prediccion = pipeline.predict(input_data)[0]
            st.success(f"### 🏁 Rendimiento Estimado: **{prediccion:.2f} MPG**")

            # Equivalencia informativa en km/l
            km_l = prediccion * 0.425144
            st.info(f"Equivalente aproximado a: **{km_l:.2f} km/l**")
        except Exception as e:
            st.error(f"Ocurrió un error al procesar la predicción: {e}")
