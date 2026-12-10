import os
from datetime import date
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression

ARCHIVO_REAL="mis_turnos.csv"
ARCHIVO_BASE="datos_simulados.csv"
COLUMNAS=["usuario", "fecha", "proteina", "sueno", "trabajo", "entrenamiento", "fatiga"]

st.set_page_config(page_title="Monitor de Fatiga", layout="wide")

@st.cache_resource
def cargar_modelo():
    df_base=pd.read_csv(ARCHIVO_BASE)
    X=df_base[["proteina", "sueno", "trabajo", "entrenamiento"]]
    y=df_base["fatiga"]

    modelo=LinearRegression()
    modelo.fit(X, y)
    return modelo

def cargar_historial():
        if not os.path.exists(ARCHIVO_REAL):
            return pd.DataFrame(columns=COLUMNAS)

        df=pd.read_csv(ARCHIVO_REAL)

        if "usuario" not in df.columns:
            df.insert(0, "usuario", "andres")
            df.to_csv(ARCHIVO_REAL, index=False)
        
        return df

modelo=cargar_modelo()
df_historial=cargar_historial()

st.sidebar.header("Perfil de Usuario")
alias_escrito=st.sidebar.text_input("Escribe tu alias:", value="andres")
usuario_activo=alias_escrito.strip().lower() or "invitado"
st.sidebar.info(f"Sesion activa: **{usuario_activo}**")

st.title("Simulador y monitor de Fatiga Perceptiva")
st.write("Mueve los controles para estimar tu desgaste del dia")

col1, col2=st.columns(2)

with col1:
    proteina=st.slider("Proteina hoy (g)", min_value=30.0, max_value=160.0, value=85.0, step=1.0)
    sueno=st.slider("Horas de sueño anoche", min_value=3.0, max_value=11.0, value=7.0, step=0.5)
with col2:
    opciones_turno={
        "0 - Dia libre":0,
        "1 - Caja":1,
        "2 - Reposicion": 2,
        "3 - Bodega": 3,
    }

    turno_elegido=st.selectbox("Tipo de turno", list(opciones_turno.keys()), index=2)
    trabajo=opciones_turno[turno_elegido]
    entrenamiento=st.slider("Minutos de entrenamiento", min_value=0, max_value=120, value=60, step=5)


entrada_df=pd.DataFrame({
    "proteina":[proteina],
    "sueno": [sueno],
    "trabajo": [trabajo],
    "entrenamiento":[entrenamiento],
})

prediccion=float(modelo.predict(entrada_df)[0])
prediccion_acotada=max(1.0, min(5.0, prediccion))

st.divider()
m1, m2=st.columns(2)
m1.metric("Fatiga Estimada(exacta)", f"{prediccion_acotada:.2f}/5")
m2.metric("Nivel Redondeado", f"{round(prediccion_acotada)}/5")

st.divider()
st.subheader(f"Guardar cierre real del dia para '{usuario_activo}'")

c_fecha, c_fatiga, c_boton=st.columns([2, 2, 1])

with c_fecha:
    fecha_registro=st.date_input("Fecha del registro", value=date.today())

with c_fatiga:
    fatiga_real=st.slider(
        "Fatiga real sentida (1= Nada, 5= Agotado)",
        min_value=1,
        max_value=5,
        value=round(prediccion_acotada),
    )

with c_boton:
    st.write("")
    st.write("")
    guardar=st.button("Guardar dia")

if guardar:    
    nueva_fila=pd.DataFrame([{
        "usuario":usuario_activo,
        "fecha": str(fecha_registro),
        "proteina":proteina,
        "sueno":sueno,
        "trabajo":trabajo,
        "entrenamiento":entrenamiento,
        "fatiga":fatiga_real,
    }])

    df_actualizado=pd.concat([df_historial, nueva_fila], ignore_index=True)
    df_actualizado.to_csv(ARCHIVO_REAL, index=False)

    st.success(f"Resitro guardado correctamente para {usuario_activo}")
    st.rerun()

st.divider()
st.subheader(f"Historial acumulado: {usuario_activo}")

df_usuario=df_historial[df_historial["usuario"]==usuario_activo].copy()
if df_usuario.empty:
    st.warning("Aun no hay registros guardados para este usario. Usa el boton de arriba para agregar")
else:
    df_usuario=df_usuario.sort_values("fecha")

    k1, k2, k3=st.columns(3)
    k1.metric("Dias registrados", len(df_usuario))
    k2.metric("Fatiga promedio", f"{df_usuario['fatiga'].mean():.2f}")
    k3.metric("Sueno promedio", f"{df_usuario['sueno'].mean():.1f}h")

    st.line_chart(df_usuario.set_index("fecha")["fatiga"])
    st.dataframe(df_usuario)

