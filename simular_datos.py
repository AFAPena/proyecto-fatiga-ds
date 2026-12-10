import csv
from datetime import date, timedelta
import numpy as np

np.random.seed(42)
DIAS=60

proteina = np.random.normal(loc=75, scale=18, size=DIAS)
proteina = np.round(np.clip(proteina, 35, 120),1)

sueno = np.random.normal(loc=6.5, scale=1.1, size=DIAS)
sueno = np.round(np.clip(sueno, 4.0, 9.5), 1)

trabajo = np.random.choice([0, 1, 2, 3], size=DIAS, p=[0.15, 0.35, 0.45, 0.05])

entrenamiento = np.random.choice([0, 45, 60, 70], size=DIAS, p=[0.55, 0.15, 0.20, 0.10])

ruido = np.random.normal(loc=0, scale=0.45, size=DIAS)

fatiga_calculada=(
    2.0
- (sueno - 7)*0.65
- (proteina - 80.0)*0.025
+ (trabajo * 0.45)
+ (entrenamiento / 60.0)*0.3
+ ruido
)

fatiga=np.round(np.clip(fatiga_calculada, 1, 5)).astype(int)

hoy=date.today()

with open("datos_simulados.csv", mode="w", newline="") as archivo:
    escritor = csv.writer(archivo)
    escritor.writerow(["fecha", "proteina", "sueno", "trabajo", "entrenamiento", "fatiga"])
    for i in range(DIAS):
        fecha_dia = hoy -timedelta(days=DIAS - i)
        escritor.writerow([
            fecha_dia,
            proteina[i],
            sueno[i],
            trabajo[i],
            entrenamiento[i],
            fatiga[i]
        ])

    print(f"listo!, se han generado {DIAS} dias en datos_simulados.csv")    