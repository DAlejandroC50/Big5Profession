%%writefile app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# Configurar la página de Streamlit
st.set_page_config(page_title="Big Five Cluster Predictor", layout="centered")

st.title("🧠 Predictor de Personalidad y Famosos (Big Five)")
st.write("Ingresa tus puntajes del test Big Five para descubrir tu cluster, famosos similares y visualizar la gráfica comparativa.")

# 1. Cargar el dataset de famosos y los modelos
@st.cache_data
def load_data_and_models():
    url = "https://raw.githubusercontent.com/gerrymay/fcaData/refs/heads/master/oceanbig5.csv"
    df = pd.read_csv(url)
    
    # Cargamos el escalador y el modelo guardados previamente
    kmeans_loaded = joblib.load('kmeans_BigFive_model.joblib')
    scaler_loaded = joblib.load('scaler_BigFive.joblib')
    
    # Asignar clusters al dataset original usando el modelo cargado
    features = ['op', 'co', 'ex', 'ag', 'ne']
    df_scaled = scaler_loaded.transform(df[features])
    df['cluster'] = kmeans_loaded.predict(df_scaled)
    
    return df, kmeans_loaded, scaler_loaded

try:
    df, kmeans, scaler = load_data_and_models()
except Exception as e:
    st.error(f"Error al cargar los modelos o los datos: {e}")
    st.stop()

# 2. Entradas del usuario en la barra lateral
st.sidebar.header("📝 Ingresa tus puntuaciones")
op_val = st.sidebar.slider("Openness (op) - Apertura", 10.0, 80.0, 45.0, step=0.1)
co_val = st.sidebar.slider("Conscientiousness (co) - Conciencia", 10.0, 80.0, 23.0, step=0.1)
ex_val = st.sidebar.slider("Extraversion (ex) - Extroversión", 10.0, 80.0, 40.0, step=0.1)
ag_val = st.sidebar.slider("Agreeableness (ag) - Amabilidad", 10.0, 80.0, 23.0, step=0.1)
ne_val = st.sidebar.slider("Neuroticism (ne) - Neuroticismo", 1.0, 80.0, 8.0, step=0.1)

# Botón para predecir
if st.sidebar.button("Calcular mi Cluster"):
    # 3. Preparar datos de entrada
    user_features = pd.DataFrame([{ 'op': op_val, 'co': co_val, 'ex': ex_val, 'ag': ag_val, 'ne': ne_val }])
    
    # Escalar y Predecir
    user_scaled = scaler.transform(user_features)
    pred_cluster = kmeans.predict(user_scaled)[0]
    
    st.success(f"🎯 Has sido clasificado en el **Cluster {pred_cluster}**")
    
    # 4. Mostrar 5 famosos en el mismo cluster
    st.subheader(f"🌟 Famosos en tu mismo Cluster ({pred_cluster})")
    famosos_cluster = df[df['cluster'] == pred_cluster].head(5)
    st.dataframe(famosos_cluster[['usuario', 'op', 'co', 'ex', 'ag', 'ne']])
    
    # 5. Gráfico de radar comparativo
    st.subheader("📊 Comparación de Perfil de Personalidad (Gráfica de Radar)")
    
    # Atributos y promedios del cluster asignado
    features_list = ['op', 'co', 'ex', 'ag', 'ne']
    num_vars = len(features_list)
    
    cluster_avg = df[df['cluster'] == pred_cluster][features_list].mean().values.tolist()
    user_values = [op_val, co_val, ex_val, ag_val, ne_val]
    
    # Cerrar el bucle del radar
    cluster_avg += cluster_avg[:1]
    user_values += user_values[:1]
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]
    
    # Configurar el gráfico polar
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    
    # Dibujar el contorno y relleno para el promedio del cluster
    ax.plot(angles, cluster_avg, color='purple', linewidth=2, linestyle='solid', label=f'Promedio Cluster {pred_cluster}')
    ax.fill(angles, cluster_avg, color='purple', alpha=0.3)
    
    # Dibujar el contorno y relleno para el usuario
    ax.plot(angles, user_values, color='orange', linewidth=2, linestyle='dashed', label='Tus Resultados')
    ax.fill(angles, user_values, color='orange', alpha=0.2)
    
    # Ajustar etiquetas de cada eje
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_thetagrids(np.degrees(angles[:-1]), features_list)
    
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    st.pyplot(fig)
