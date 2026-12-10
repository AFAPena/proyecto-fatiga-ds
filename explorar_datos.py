import pandas as pd

df=pd.read_csv("datos_simulados.csv")
mapa_trabajo={0:"libre", 1:"normal", 2:"pesado"}
df["tipo_trabajo"] = df["trabajo"].map(mapa_trabajo).astype("category")
print("\n---PROMEDIO SEGUN TIPO DE TRABAJO---")
print(df.groupby("tipo_trabajo", observed=False)[["fatiga", "sueno", "proteina"]].mean())
print("\n---CORRELACION CON LA FATIGA---")
correlaciones=df.corr(numeric_only=True)
print(correlaciones["fatiga"].sort_values())
print("\n---PRIMEROS 5 REGISTROS---")
print(df.head())
print("\n---ESTRUCTURA DE LA TABLA---")
print(df.info())
print("\n---RESUMEN ESTADISTICO---")
print(df.describe())
print("\n=== CANTIDAD DE DÍAS POR TIPO DE TRABAJO ===")
print(df["tipo_trabajo"].value_counts())