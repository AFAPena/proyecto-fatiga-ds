# Monitor y Predictor de Fatiga Perceptiva

Aplicación web interactiva de Ciencia de Datos que estima el nivel de fatiga diaria (escala 1 a 5) a partir de variables de hábitos y carga física —proteína diaria, horas de sueño, tipo de turno laboral y minutos de entrenamiento— y almacena el historial real por usuario en una base de datos en la nube.

**Demo en vivo:** [Abrir aplicación en Streamlit](https://predictor-fatiga-afapena.streamlit.app/)

## Stack Tecnológico
* **Lenguaje y análisis:** Python, Pandas
* **Machine Learning:** Scikit-learn (`LinearRegression`)
* **Interfaz y despliegue:** Streamlit Community Cloud
* **Base de datos en la nube:** Supabase (PostgreSQL consumido vía Data API REST con `requests`)
* **Control de versiones:** Git y GitHub (versionado semántico `v1.0` y `v1.1`)

## Funcionalidades Principales
* **Simulación en tiempo real:** Sliders interactivos para predecir la fatiga estimada exacta y redondeada según la jornada.
* **Registro multiusuario:** Almacenamiento persistente del cierre real del día filtrado por alias de usuario.
* **Panel de seguimiento:** KPIs automáticos (días registrados, fatiga promedio, sueño promedio), gráfico de evolución temporal y tabla histórica.
* **Respaldo híbrido:** Se conecta a Supabase mediante `st.secrets` en producción y recurre automáticamente a un CSV local (`mis_turnos.csv`) si se ejecuta sin credenciales en entorno local.

## Evolución del Proyecto
* **`v1.0`:** Modelo inicial de regresión lineal, interfaz en Streamlit y persistencia en archivo CSV local.
* **`v1.1`:** Migración de almacenamiento a PostgreSQL en la nube (Supabase) mediante API REST y manejo seguro de credenciales.

## Ejecución Local
```bash
git clone [https://github.com/AFAPena/proyecto-fatiga-ds.git](https://github.com/AFAPena/proyecto-fatiga-ds.git)
cd proyecto-fatiga-ds
pip install -r requirements.txt
streamlit run app_fatiga.py
```