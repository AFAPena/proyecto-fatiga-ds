import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

df=pd.read_csv("datos_simulados.csv")

X=df[["proteina", "sueno", "trabajo", "entrenamiento"]]
y=df["fatiga"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

modelo=LinearRegression()
modelo.fit(X_train, y_train)

print("PESOS APRENDIDOS POR EL MODELO")
for variable, peso in zip(X.columns, modelo.coef_):
    print(f"- {variable:14s}: {peso: .4f}")
print(f"- Intercepto (b) : {modelo.intercept_:.4f}")

predicciones=modelo.predict(X_test)
error_medio=mean_absolute_error(y_test, predicciones)
print("\n EXAMEN EN DATOS NUEVOS")
print(f"Error Absoluto Medio (MAE): {error_medio:.2f} puntos (en escala de 1 a 5)")

dia_nuevo=pd.DataFrame({
    "proteina":[75.0],
    "sueno": [5.5],
    "trabajo":[2],
    "entrenamiento": [45]    
})

fatiga_estimada=modelo.predict(dia_nuevo)[0]
print("\n PREDICCION PARA UN NUEVO DIA")
print(f"Fatiga estimada: {fatiga_estimada:.2f} (redondeado: {round(fatiga_estimada)}/5)")