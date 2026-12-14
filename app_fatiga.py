import os
from datetime import date
import pandas as pd
import requests
import streamlit as st
from sklearn.linear_model import LinearRegression

ARCHIVO_REAL = "mis_turnos.csv"
ARCHIVO_BASE = "datos_simulados.csv"
TABLA_SUPABASE = "registros_fatiga"
COLUMNAS = ["usuario", "fecha", "proteina", "sueno", "trabajo", "entrenamiento", "fatiga"]

st.set_page_config(page_title="Monitor de Fatiga", layout="wide")


def obtener_credenciales_supabase():
    try:
        url = st.secrets["SUPABASE_URL"].strip().rstrip("/")
        key = st.secrets["SUPABASE_KEY"].strip()
        if url.endswith("/rest/v1"):
            url = url[:-8]
        if url and key:
            return url, key
    except Exception:
        pass
    return None, None


def headers_supabase(key):
    headers = {
        "apikey": key,
        "Content-Type": "application/json",
    }
    if key.startswith("eyJ"):
        headers["Authorization"] = f"Bearer {key}"
    return headers


@st.cache_resource
def cargar_modelo():
    df_base = pd.read_csv(ARCHIVO_BASE)
    X = df_base[["proteina", "sueno", "trabajo", "entrenamiento"]]
    y = df_base["fatiga"]

    modelo = LinearRegression()
    modelo.fit(X, y)
    return modelo


def cargar_historial(supabase_url, supabase_key):
    if supabase_url and supabase_key:
        endpoint = f"{supabase_url}/rest/v1/{TABLA_SUPABASE}"
        params = {
            "select": ",".join(COLUMNAS),
            "order": "fecha.asc",
        }
        resp = requests.get(
            endpoint,
            headers=headers_supabase(supabase_key),
            params=params,
            timeout=10,
        )
        resp.raise_for_status()
        datos = resp.json()
        if not datos:
            return pd.DataFrame(columns=COLUMNAS)
        return pd.DataFrame(datos)[COLUMNAS]

    if not os.path.exists(ARCHIVO_REAL):
        return pd.DataFrame(columns=COLUMNAS)

    df = pd.read_csv(ARCHIVO_REAL)
    if "usuario" not in df.columns:
        df.insert(0, "usuario", "andres")
        df.to_csv(ARCHIVO_REAL, index=False)
    return df


def guardar_registro(nueva_fila, df_historial, supabase_url, supabase_key):
    if supabase_url and supabase_key:
        endpoint = f"{supabase_url}/rest/v1/{TABLA_SUPABASE}"
        resp = requests.post(
            endpoint,
            headers=headers_supabase(supabase_key),
            json=nueva_fila,
            timeout=10,
        )
        resp.raise_for_status()
        return

    df_actualizado = pd.concat(
        [df_historial, pd.DataFrame([nueva_fila])],
        ignore_index=True,
    )
    df_actualizado.to_csv(ARCHIVO_REAL, index=False)


supabase_url, supabase_key = obtener_credenciales_supabase()
usando_nube = bool(supabase_url and supabase_key)

modelo = cargar_modelo()

try:
    df_historial = cargar_historial(supabase_url, supabase_key)
except Exception as e:
    st.error(f"Error al conectar con Supabase: {e}")
    df_historial = pd.DataFrame(columns=COLUMNAS)

st.sidebar.header("Perfil de Usuario")
alias_escrito = st.sidebar.text_input("Escribe tu alias:", value="andres")
usuario_activo = alias_escrito.strip().lower() or "invitado"
st.sidebar.info(f"Sesión activa: **{usuario_activo}**")

if usando_nube:
    st.sidebar.success("Base de datos: Supabase (Nube)")
else:
    st.sidebar.warning("Base de datos: CSV local")

st.title("Simulador y Monitor de Fatiga Perceptiva")
st.write("Mueve los controles para estimar tu desgaste del día")

col1, col2 = st.columns(2)

with col1:
    proteina = st.slider("Proteína hoy (g)", min_value=30.0, max_value=160.0, value=85.0, step=1.0)
    sueno = st.slider("Horas de sueño anoche", min_value=3.0, max_value=11.0, value=7.0, step=0.5)
with col2:
    opciones_turno = {
        "0 - Día libre": 0,
        "1 - Caja": 1,
        "2 - Reposición": 2,
        "3 - Bodega": 3,
    }

    turno_elegido = st.selectbox("Tipo de turno", list(opciones_turno.keys()), index=2)
    trabajo = opciones_turno[turno_elegido]
    entrenamiento = st.slider("Minutos de entrenamiento", min_value=0, max_value=120, value=60, step=5)

entrada_df = pd.DataFrame({
    "proteina": [proteina],
    "sueno": [sueno],
    "trabajo": [trabajo],
    "entrenamiento": [entrenamiento],
})

prediccion = float(modelo.predict(entrada_df)[0])
prediccion_acotada = max(1.0, min(5.0, prediccion))

st.divider()
m1, m2 = st.columns(2)
m1.metric("Fatiga Estimada (exacta)", f"{prediccion_acotada:.2f}/5")
m2.metric("Nivel Redondeado", f"{round(prediccion_acotada)}/5")

st.divider()
st.subheader(f"Guardar cierre real del día para '{usuario_activo}'")

c_fecha, c_fatiga, c_boton = st.columns([2, 2, 1])

with c_fecha:
    fecha_registro = st.date_input("Fecha del registro", value=date.today())

with c_fatiga:
    fatiga_real = st.slider(
        "Fatiga real sentida (1 = Nada, 5 = Agotado)",
        min_value=1,
        max_value=5,
        value=round(prediccion_acotada),
    )

with c_boton:
    st.write("")
    st.write("")
    guardar = st.button("Guardar día")

if guardar:
    nueva_fila = {
        "usuario": usuario_activo,
        "fecha": str(fecha_registro),
        "proteina": float(proteina),
        "sueno": float(sueno),
        "trabajo": int(trabajo),
        "entrenamiento": int(entrenamiento),
        "fatiga": int(fatiga_real),
    }

    try:
        guardar_registro(nueva_fila, df_historial, supabase_url, supabase_key)
        st.success(f"Registro guardado correctamente para {usuario_activo}")
        st.rerun()
    except Exception as e:
        st.error(f"No se pudo guardar el registro: {e}")

st.divider()
st.subheader(f"Historial acumulado: {usuario_activo}")

df_usuario = df_historial[df_historial["usuario"] == usuario_activo].copy()
if df_usuario.empty:
    st.warning("Aún no hay registros guardados para este usuario. Usa el botón de arriba para agregar uno.")
else:
    df_usuario = df_usuario.sort_values("fecha")

    k1, k2, k3 = st.columns(3)
    k1.metric("Días registrados", len(df_usuario))
    k2.metric("Fatiga promedio", f"{df_usuario['fatiga'].mean():.2f}")
    k3.metric("Sueño promedio", f"{df_usuario['sueno'].mean():.1f}h")

    st.line_chart(df_usuario.set_index("fecha")["fatiga"])
    st.dataframe(df_usuario)