import pandas as pd
from sklearn.linear_model import LinearRegression

df=pd.read_csv("datos_simulados.csv")
X=df[["proteina", "sueno", "trabajo", "entrenamiento"]]
y=df["fatiga"]

modelo=LinearRegression()
modelo.fit(X,y)

print("SIMULADOR DE FATIGA PARA HOY")
proteina=float(input("1. Gramos de proteina estimados hoy: "))
sueno=float(input("2. Horas de sueño estimadas en la noche: "))
trabajo=float(input("3. Tipo de trabajo hoy (0= Libre, 1=caja, 2=reposición, 3=bodega): "))
entrenamiento=float(input("4. Tiempo de entrenamiento estimadas hoy (minutos, 0 si no entrenas): "))

hoy_df=pd.DataFrame({
    "proteina":[proteina],
    "sueno":[sueno],
    "trabajo":[trabajo],
    "entrenamiento":[entrenamiento]
})

prediccion=modelo.predict(hoy_df)[0]

prediccion_acotada=max(1.0, min(5.0, prediccion))

print("\n PRONOSTICO DE FATIGA PARA HOY")
print(f"Nivel de fatiga estimado: {prediccion_acotada:.2f} /5 (redondeado: {round(prediccion_acotada)})")

