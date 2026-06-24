import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    # Nombres de las columnas del dataset WDBC
    columns = [
        'id', 'diagnosis',
        'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean',
        'smoothness_mean', 'compactness_mean', 'concavity_mean',
        'concave_points_mean', 'symmetry_mean', 'fractal_dimension_mean',
        'radius_se', 'texture_se', 'perimeter_se', 'area_se',
        'smoothness_se', 'compactness_se', 'concavity_se',
        'concave_points_se', 'symmetry_se', 'fractal_dimension_se',
        'radius_worst', 'texture_worst', 'perimeter_worst', 'area_worst',
        'smoothness_worst', 'compactness_worst', 'concavity_worst',
        'concave_points_worst', 'symmetry_worst', 'fractal_dimension_worst'
    ]

    # Cargar el CSV
    data = pd.read_csv("data.csv", header=None, names=columns)
    data['diagnosis'] = data['diagnosis'].map({'M': 1, 'B': 0})

    # Resumen general
    print("\n🔹 Primeras filas del dataset:")
    print(data.head())
    print("\n🔹 Información del dataset:")
    print(data.info())
    print("\n🔹 Estadísticas descriptivas:")
    print(data.describe())

    # Distribución del diagnóstico (0 = benigno, 1 = maligno)
    plt.figure(figsize=(6, 4))
    diagnosis_counts = data['diagnosis'].value_counts().sort_index()  # 0 luego 1
    plt.bar(
        ['Benigno', 'Maligno'],
        diagnosis_counts,
        color=['green', 'red']
    )
    plt.title("Distribución de tumores")
    plt.ylabel("Número de casos")
    plt.savefig("grafico_diagnostico.png")
    plt.close()


    # Correlación con la clase
    correlations = data.drop(['id'], axis=1).corr()['diagnosis'].sort_values(ascending=False)
    print("\n🔹 Correlación con 'diagnosis':")
    print(correlations)

    # Matriz de correlación completa
    plt.figure(figsize=(14, 12))
    sns.heatmap(data.drop(['id'], axis=1).corr(), cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Matriz de correlación")
    plt.tight_layout()
    plt.savefig("matriz_correlacion.png")
    plt.close()

    # Histograma de radius_mean según clase
    plt.figure(figsize=(8, 5))
    sns.histplot(data, x='radius_mean', hue='diagnosis', bins=30, kde=True)
    plt.title("Distribución de radius_mean según diagnóstico")
    plt.savefig("radius_mean_vs_diagnosis.png")
    plt.close()

    # Boxplots de features importantes vs diagnóstico
    plt.figure(figsize=(12, 6))
    sns.boxplot(x='diagnosis', y='radius_mean', data=data)
    plt.title("Distribución de radius_mean por diagnóstico")
    plt.savefig("boxplot_radius_mean.png")
    plt.close()

    # Pairplot de las 5 features más correlacionadas (puede tardar)
    top_features = correlations.abs().sort_values(ascending=False).index[1:6]
    sns.pairplot(data, vars=top_features, hue='diagnosis', palette={0:'green', 1:'red'})
    plt.savefig("pairplot_top_features.png")
    plt.close()

    print("\n✅ Gráficos guardados: ")
    print(" - grafico_diagnostico.png")
    print(" - matriz_correlacion.png")
    print(" - radius_mean_vs_diagnosis.png")
    print(" - boxplot_radius_mean.png")
    print(" - pairplot_top_features.png")

if __name__ == "__main__":
    main()
