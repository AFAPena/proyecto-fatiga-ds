import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

df=pd.read_csv("datos_simulados.csv")

nombres_turnos={0:"Libre", 1: "Caja", 2: "Reposicion", 3: "Bodega"}
df["turnos_nombre"]=df["trabajo"].map(nombres_turnos)

fig, axes=plt.subplots(2, 2, figsize=(11, 8))
fig.suptitle("Analisis Visual de Fatiga Perceptiva (60 dias)", fontsize=14, fontweight="bold")

#1. Fatiga promedio por turno
promedios_turno=df.groupby("trabajo")["fatiga"].mean()
etiquetas=[nombres_turnos[i] for i in promedios_turno.index]
axes[0, 0].bar(etiquetas, promedios_turno.values, color=["#4CAF50", "#2196F3", "#FF9800"])
axes[0, 0].set_title("1. Fatiga promedio por turno")
axes[0, 0].set_ylabel("Fatiga promedio (1 a 5)")
axes[0, 0].set_ylim(0, 5)
axes[0, 0].grid(axis="y", linestyle="--", alpha=0.5)

#2. Horas de sueño vs Fatiga
axes[0, 1].scatter(df["sueno"], df["fatiga"], color="#673AB7", alpha=0.6, edgecolors="black")
axes[0, 1].set_title("2. Horas de sueño vs Fatiga")
axes[0, 1].set_xlabel("horas de sueño")
axes[0, 1].set_ylabel("Nivel de fatiga (1 a 5)")
axes[0, 1].set_yticks([1, 2, 3, 4, 5])
axes[0, 1].grid(True, linestyle="--", alpha=0.5)

#3. Proteina vs Fatiga
axes[1, 0].scatter(df["proteina"], df["fatiga"], color="#009688", alpha=0.6, edgecolors="black")
#5. Regresion lineal sueño vs fatiga
# Ajuste lineal de grado 1 (recta y = m*x + b)
m, b = np.polyfit(df["sueno"], df["fatiga"], 1)
axes[0, 1].plot(df["sueno"], m * df["sueno"] + b, color="red", linewidth=2, label=f"Tendencia (m={m:.2f})")
axes[0, 1].legend()
axes[1, 0].set_title("3. Consumo de Proteína vs. Fatiga (corr = -0.41)")
axes[1, 0].set_xlabel("Proteína Diaria (gramos)")
axes[1, 0].set_ylabel("Nivel de Fatiga (1 a 5)")
axes[1, 0].set_yticks([1, 2, 3, 4, 5])
axes[1, 0].grid(True, linestyle="--", alpha=0.5)

#4. Nivel de fatiga (frecuencia)
axes[1, 1].hist(df["fatiga"], bins=5, color="#FF5722", edgecolor="black", alpha=0.7)
axes[1, 1].set_title("4. Distribución del Nivel de Fatiga")
axes[1, 1].set_xlabel("Nivel de Fatiga (1 a 5)")
axes[1, 1].set_ylabel("Frecuencia")
axes[1, 1].set_xticks([1, 2, 3, 4, 5])
axes[1, 1].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("analisis_fatiga.png", dpi=150)
print("¡Listo! Gráfico guardado como analisis_fatiga.png")
plt.show()