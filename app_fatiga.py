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

TEXTOS = {
    "English": {
        "sidebar_profile": "User Profile",
        "alias_label": "Enter your alias:",
        "active_session": "Active session:",
        "db_cloud": "Database: Supabase (Cloud)",
        "db_local": "Database: Local CSV",
        "db_error": "Error connecting to Supabase",
        "title": "Perceived Fatigue Monitor & Predictor",
        "subtitle": "Adjust the controls to estimate your daily fatigue level",
        "protein": "Protein today (g)",
        "sleep": "Hours of sleep last night",
        "shift_label": "Shift type",
        "shifts": {
            "0 - Day off": 0,
            "1 - Cashier": 1,
            "2 - Stocking": 2,
            "3 - Warehouse": 3,
        },
        "training": "Training minutes",
        "metric_exact": "Estimated Fatigue (exact)",
        "metric_rounded": "Rounded Level",
        "save_header": "Save real end-of-day log for",
        "date_label": "Log date",
        "real_fatigue": "Real perceived fatigue (1 = None, 5 = Exhausted)",
        "save_button": "Save day",
        "save_success": "Log saved successfully for",
        "save_error": "Could not save log",
        "history_header": "Accumulated history:",
        "empty_warning": "No logs saved for this user yet. Use the button above to add one.",
        "kpi_days": "Logged days",
        "kpi_avg_fatigue": "Average fatigue",
        "kpi_avg_sleep": "Average sleep",
        "col_names": {
            "usuario": "user",
            "fecha": "date",
            "proteina": "protein_g",
            "sueno": "sleep_h",
            "trabajo": "shift",
            "entrenamiento": "training_min",
            "fatiga": "fatigue",
        },
    },
    "Español": {
        "sidebar_profile": "Perfil de Usuario",
        "alias_label": "Escribe tu alias:",
        "active_session": "Sesión activa:",
        "db_cloud": "Base de datos: Supabase (Nube)",
        "db_local": "Base de datos: CSV local",
        "db_error": "Error al conectar con Supabase",
        "title": "Simulador y Monitor de Fatiga Perceptiva",
        "subtitle": "Mueve los controles para estimar tu desgaste del día",
        "protein": "Proteína hoy (g)",
        "sleep": "Horas de sueño anoche",
        "shift_label": "Tipo de turno",
        "shifts": {
            "0 - Día libre": 0,
            "1 - Caja": 1,
            "2 - Reposición": 2,
            "3 - Bodega": 3,
        },
        "training": "Minutos de entrenamiento",
        "metric_exact": "Fatiga Estimada (exacta)",
        "metric_rounded": "Nivel Redondeado",
        "save_header": "Guardar cierre real del día para",
        "date_label": "Fecha del registro",
        "real_fatigue": "Fatiga real sentida (1 = Nada, 5 = Agotado)",
        "save_button": "Guardar día",
        "save_success": "Registro guardado correctamente para",
        "save_error": "No se pudo guardar el registro",
        "history_header": "Historial acumulado:",
        "empty_warning": "Aún no hay registros guardados para este usuario. Usa el botón de arriba para agregar uno.",
        "kpi_days": "Días registrados",
        "kpi_avg_fatigue": "Fatiga promedio",
        "kpi_avg_sleep": "Sueño promedio",
        "col_names": {
            "usuario": "usuario",
            "fecha": "fecha",
            "proteina": "proteina",
            "sueno": "sueno",
            "trabajo": "trabajo",
            "entrenamiento": "entrenamiento",
            "fatiga": "fatiga",
        },
    },
}

st.set_page_config(page_title="Fatigue Monitor", layout="wide")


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


idioma = st.sidebar.radio("Language / Idioma", ["English", "Español"], horizontal=True)
t = TEXTOS[idioma]

supabase_url, supabase_key = obtener_credenciales_supabase()
usando_nube = bool(supabase_url and supabase_key)

modelo = cargar_modelo()

try:
    df_historial = cargar_historial(supabase_url, supabase_key)
except Exception as e:
    st.error(f"{t['db_error']}: {e}")
    df_historial = pd.DataFrame(columns=COLUMNAS)

st.sidebar.header(t["sidebar_profile"])
alias_escrito = st.sidebar.text_input(t["alias_label"], value="andres")
usuario_activo = alias_escrito.strip().lower() or "guest"
st.sidebar.info(f"{t['active_session']} **{usuario_activo}**")

if usando_nube:
    st.sidebar.success(t["db_cloud"])
else:
    st.sidebar.warning(t["db_local"])

st.title(t["title"])
st.write(t["subtitle"])

col1, col2 = st.columns(2)

with col1:
    proteina = st.slider(t["protein"], min_value=30.0, max_value=160.0, value=85.0, step=1.0)
    sueno = st.slider(t["sleep"], min_value=3.0, max_value=11.0, value=7.0, step=0.5)
with col2:
    opciones_turno = t["shifts"]
    turno_elegido = st.selectbox(t["shift_label"], list(opciones_turno.keys()), index=2)
    trabajo = opciones_turno[turno_elegido]
    entrenamiento = st.slider(t["training"], min_value=0, max_value=120, value=60, step=5)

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
m1.metric(t["metric_exact"], f"{prediccion_acotada:.2f}/5")
m2.metric(t["metric_rounded"], f"{round(prediccion_acotada)}/5")

st.divider()
st.subheader(f"{t['save_header']} '{usuario_activo}'")

c_fecha, c_fatiga, c_boton = st.columns([2, 2, 1])

with c_fecha:
    fecha_registro = st.date_input(t["date_label"], value=date.today())

with c_fatiga:
    fatiga_real = st.slider(
        t["real_fatigue"],
        min_value=1,
        max_value=5,
        value=round(prediccion_acotada),
    )

with c_boton:
    st.write("")
    st.write("")
    guardar = st.button(t["save_button"])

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
        st.success(f"{t['save_success']} {usuario_activo}")
        st.rerun()
    except Exception as e:
        st.error(f"{t['save_error']}: {e}")

st.divider()
st.subheader(f"{t['history_header']} {usuario_activo}")

df_usuario = df_historial[df_historial["usuario"] == usuario_activo].copy()
if df_usuario.empty:
    st.warning(t["empty_warning"])
else:
    df_usuario = df_usuario.sort_values("fecha")

    k1, k2, k3 = st.columns(3)
    k1.metric(t["kpi_days"], len(df_usuario))
    k2.metric(t["kpi_avg_fatigue"], f"{df_usuario['fatiga'].mean():.2f}")
    k3.metric(t["kpi_avg_sleep"], f"{df_usuario['sueno'].mean():.1f}h")

    st.line_chart(df_usuario.set_index("fecha")["fatiga"])
    st.dataframe(df_usuario.rename(columns=t["col_names"]))