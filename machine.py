import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
# Dados fictícios para treinamento para simular uma previsão do tempo
dias = np.array([1, 2, 3, 4, 5, 6, 7])
temperaturas = np.array([22, 21, 23, 10, 17, 21, 25])

#Criando um Dataframe
df=pd.DataFrame({'Dias':dias,'Temperaturas':temperaturas})

#Ajuste do modelo usando regeressão linear
modelo=LinearRegression()
modelo.fit(df[['Dias']],df['Temperaturas'])

#realizando a previsão para o dia seguinte
dia_seguinte = np.array([[8]])  # Previsão para o dia
previsao= modelo.predict(dia_seguinte)

print(f'Previsão do tempo para o dia seguinte : {previsao[0]:.2f}°C')

#Gráfico usando matplotlib
plt.scatter(dias,temperaturas,color='red',label='Temperaturas Reais')
plt.scatter(dia_seguinte, previsao, color='blue', label='Previsão')
plt.xlabel('Dias')
plt.ylabel('Temperaturas (°C)')
plt.legend()
plt.show()