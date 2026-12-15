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
        "title": "Perceived Fatigue Monitor",
        "subtitle": "Estimate your daily wear and track your real energy over time.",
        "how_title": "How does this app work? (3 quick steps)",
        "how_body": (
            "1. **Set your alias** at the top so your history stays private to your name.\n"
            "2. **Simulate your day** with the sliders to get an instant fatigue estimate (1 = Fresh, 5 = Exhausted).\n"
            "3. **Save your real feeling** at the end of the day. Only 1 log per day is stored—saving the same date again updates it."
        ),
        "alias_label": "Your alias (username)",
        "alias_help": "Type your name or nickname to load and save your own history.",
        "db_cloud": "Connected to Supabase (Cloud)",
        "db_local": "Running on local CSV",
        "db_error": "Error connecting to Supabase",
        "tab_predict": "Predict & Log",
        "tab_history": "My History",
        "step1_header": "1. Enter your day's workload & habits",
        "step2_header": "2. Estimated fatigue",
        "step3_header": "3. Save your real end-of-day log",
        "protein": "Protein today (g)",
        "sleep": "Hours of sleep last night",
        "shift_label": "Shift type",
        "shifts": {
            "0 - Day off": 0,
            "1 - Cashier": 1,
            "2 - Stocking": 2,
            "3 - Warehouse": 3,
        },
        "shift_names": {
            0: "Day off",
            1: "Cashier",
            2: "Stocking",
            3: "Warehouse",
        },
        "training": "Training minutes",
        "metric_exact": "Estimated Score",
        "metric_rounded": "Rounded Level",
        "level_low": "Low fatigue (1.0 - 2.4): Manageable day with good recovery margin.",
        "level_med": "Moderate fatigue (2.5 - 3.7): Watch your sleep and nutrition tonight.",
        "level_high": "High fatigue (3.8 - 5.0): Heavy workload—prioritize rest.",
        "date_label": "Log date",
        "real_fatigue": "How tired did you actually feel? (1 = Fresh, 5 = Exhausted)",
        "exists_notice": "You already have a log for this date. Saving will update it.",
        "save_button": "Save day",
        "update_button": "Update day",
        "save_success": "Day saved for",
        "update_success": "Day updated for",
        "save_error": "Could not save log",
        "history_header": "History for",
        "empty_warning": "No logs saved for this alias yet. Go to 'Predict & Log' to add your first day.",
        "kpi_days": "Logged days",
        "kpi_avg_fatigue": "Avg. fatigue",
        "kpi_avg_sleep": "Avg. sleep",
        "col_names": {
            "fecha": "Date",
            "proteina": "Protein (g)",
            "sueno": "Sleep (h)",
            "trabajo": "Shift",
            "entrenamiento": "Training (min)",
            "fatiga": "Real Fatigue",
        },
    },
    "Español": {
        "title": "Monitor de Fatiga Perceptiva",
        "subtitle": "Estima tu desgaste diario y registra tu energía real día a día.",
        "how_title": "¿Cómo funciona esta app? (3 pasos rápidos)",
        "how_body": (
            "1. **Escribe tu alias** arriba para ver y guardar tu propio historial.\n"
            "2. **Simula tu día** moviendo los controles para estimar tu fatiga (1 = Fresco, 5 = Agotado).\n"
            "3. **Guarda tu fatiga real** al terminar el día. Solo se guarda 1 registro por fecha; si vuelves a guardar el mismo día, se actualiza."
        ),
        "alias_label": "Tu alias (nombre de usuario)",
        "alias_help": "Escribe tu nombre o apodo para cargar y guardar tu propio historial.",
        "db_cloud": "Conectado a Supabase (Nube)",
        "db_local": "Usando archivo CSV local",
        "db_error": "Error al conectar con Supabase",
        "tab_predict": "Simular y Registrar",
        "tab_history": "Mi Historial",
        "step1_header": "1. Ingresa los datos de tu día",
        "step2_header": "2. Fatiga estimada",
        "step3_header": "3. Guarda tu cierre real del día",
        "protein": "Proteína hoy (g)",
        "sleep": "Horas de sueño anoche",
        "shift_label": "Tipo de turno",
        "shifts": {
            "0 - Día libre": 0,
            "1 - Caja": 1,
            "2 - Reposición": 2,
            "3 - Bodega": 3,
        },
        "shift_names": {
            0: "Día libre",
            1: "Caja",
            2: "Reposición",
            3: "Bodega",
        },
        "training": "Minutos de entrenamiento",
        "metric_exact": "Puntaje Estimado",
        "metric_rounded": "Nivel Redondeado",
        "level_low": "Fatiga baja (1.0 - 2.4): Día manejable con buen margen de recuperación.",
        "level_med": "Fatiga moderada (2.5 - 3.7): Cuida el sueño y la alimentación hoy.",
        "level_high": "Fatiga alta (3.8 - 5.0): Carga exigente—prioriza el descanso.",
        "date_label": "Fecha del registro",
        "real_fatigue": "¿Qué tan agotado terminaste realmente? (1 = Fresco, 5 = Agotado)",
        "exists_notice": "Ya tienes un registro para esta fecha. Si guardas de nuevo, se actualizará.",
        "save_button": "Guardar día",
        "update_button": "Actualizar día",
        "save_success": "Día guardado para",
        "update_success": "Día actualizado para",
        "save_error": "No se pudo guardar el registro",
        "history_header": "Historial de",
        "empty_warning": "Aún no hay registros para este alias. Ve a 'Simular y Registrar' para agregar tu primer día.",
        "kpi_days": "Días registrados",
        "kpi_avg_fatigue": "Fatiga promedio",
        "kpi_avg_sleep": "Sueño promedio",
        "col_names": {
            "fecha": "Fecha",
            "proteina": "Proteína (g)",
            "sueno": "Sueño (h)",
            "trabajo": "Turno",
            "entrenamiento": "Entrenamiento (min)",
            "fatiga": "Fatiga Real",
        },
    },
}

st.set_page_config(page_title="Fatigue Monitor", layout="centered")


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


def headers_supabase(key, upsert=False):
    headers = {
        "apikey": key,
        "Content-Type": "application/json",
    }
    if key.startswith("eyJ"):
        headers["Authorization"] = f"Bearer {key}"
    if upsert:
        headers["Prefer"] = "resolution=merge-duplicates"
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
        params = {"on_conflict": "usuario,fecha"}
        resp = requests.post(
            endpoint,
            headers=headers_supabase(supabase_key, upsert=True),
            params=params,
            json=nueva_fila,
            timeout=10,
        )
        resp.raise_for_status()
        return

    if not df_historial.empty:
        mascara = (df_historial["usuario"] == nueva_fila["usuario"]) & (
            df_historial["fecha"].astype(str) == str(nueva_fila["fecha"])
        )
        df_historial = df_historial[~mascara]

    df_actualizado = pd.concat(
        [df_historial, pd.DataFrame([nueva_fila])],
        ignore_index=True,
    )
    df_actualizado.to_csv(ARCHIVO_REAL, index=False)


# Barra superior visible en celular y escritorio
top_col1, top_col2 = st.columns([2, 1])
with top_col2:
    idioma = st.radio("Language / Idioma", ["English", "Español"], horizontal=True)

t = TEXTOS[idioma]

with top_col1:
    alias_escrito = st.text_input(t["alias_label"], value="demo", help=t["alias_help"])

usuario_activo = alias_escrito.strip().lower() or "demo"

supabase_url, supabase_key = obtener_credenciales_supabase()
usando_nube = bool(supabase_url and supabase_key)
modelo = cargar_modelo()

try:
    df_historial = cargar_historial(supabase_url, supabase_key)
except Exception as e:
    st.error(f"{t['db_error']}: {e}")
    df_historial = pd.DataFrame(columns=COLUMNAS)

st.title(t["title"])
st.caption(f"{t['subtitle']}  ·  {t['db_cloud'] if usando_nube else t['db_local']}")

with st.expander(t["how_title"]):
    st.markdown(t["how_body"])

if "mensaje_ok" in st.session_state:
    st.success(st.session_state.pop("mensaje_ok"))

df_usuario = df_historial[df_historial["usuario"] == usuario_activo].copy()

tab1, tab2 = st.tabs([t["tab_predict"], t["tab_history"]])

with tab1:
    st.subheader(t["step1_header"])
    col1, col2 = st.columns(2)
    with col1:
        proteina = st.slider(t["protein"], min_value=30.0, max_value=160.0, value=85.0, step=1.0)
        sueno = st.slider(t["sleep"], min_value=3.0, max_value=11.0, value=7.0, step=0.5)
    with col2:
        opciones_turno = t["shifts"]
        turno_elegido = st.selectbox(t["shift_label"], list(opciones_turno.keys()), index=1)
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
    st.subheader(t["step2_header"])
    m1, m2 = st.columns(2)
    m1.metric(t["metric_exact"], f"{prediccion_acotada:.2f} / 5")
    m2.metric(t["metric_rounded"], f"{round(prediccion_acotada)} / 5")

    if prediccion_acotada < 2.5:
        st.success(t["level_low"])
    elif prediccion_acotada < 3.8:
        st.warning(t["level_med"])
    else:
        st.error(t["level_high"])

    st.divider()
    st.subheader(f"{t['step3_header']} ({usuario_activo})")

    fecha_registro = st.date_input(t["date_label"], value=date.today())
    ya_existe = (
        not df_usuario.empty
        and str(fecha_registro) in df_usuario["fecha"].astype(str).values
    )
    if ya_existe:
        st.info(t["exists_notice"])

    fatiga_real = st.slider(
        t["real_fatigue"],
        min_value=1,
        max_value=5,
        value=round(prediccion_acotada),
    )

    etiqueta_boton = t["update_button"] if ya_existe else t["save_button"]
    if st.button(etiqueta_boton, type="primary"):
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
            prefijo = t["update_success"] if ya_existe else t["save_success"]
            st.session_state["mensaje_ok"] = f"{prefijo} '{usuario_activo}' ({fecha_registro})"
            st.rerun()
        except Exception as e:
            st.error(f"{t['save_error']}: {e}")

with tab2:
    st.subheader(f"{t['history_header']} {usuario_activo}")
    if df_usuario.empty:
        st.warning(t["empty_warning"])
    else:
        df_usuario = df_usuario.sort_values("fecha")

        k1, k2, k3 = st.columns(3)
        k1.metric(t["kpi_days"], len(df_usuario))
        k2.metric(t["kpi_avg_fatigue"], f"{df_usuario['fatiga'].mean():.2f}")
        k3.metric(t["kpi_avg_sleep"], f"{df_usuario['sueno'].mean():.1f}h")

        st.line_chart(df_usuario.set_index("fecha")["fatiga"])

        df_mostrar = df_usuario[["fecha", "proteina", "sueno", "trabajo", "entrenamiento", "fatiga"]].copy()
        df_mostrar["trabajo"] = df_mostrar["trabajo"].map(t["shift_names"])
        st.dataframe(df_mostrar.rename(columns=t["col_names"]), hide_index=True)