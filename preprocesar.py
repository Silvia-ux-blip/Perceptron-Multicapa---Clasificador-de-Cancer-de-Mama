import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np

def preprocess_data(test_size=0.2, random_state=42):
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
    data = pd.read_csv("data.csv", header=None, names=columns)
    data['diagnosis'] = data['diagnosis'].map({'M': 1, 'B': 0})
    
    # Eliminar columnas no relevantes
    data = data.drop(columns=['id'])
    
    # Separar features y target
    X = data.drop(columns=['diagnosis'])
    y = data['diagnosis']
    
    # Normalización (crucial para redes neuronales)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Convertir a one-hot encoding (2 clases)
    y_onehot = np.eye(2)[y.astype(int)]
    
    # Dividir en train/val
    X_train, X_val, y_train, y_val = train_test_split(
        X_scaled, y_onehot, 
        test_size=test_size, 
        random_state=random_state,
        stratify=y  # Mantener proporción de clases
    )
    
    # Guardar datos preprocesados
    np.savez('preprocessed_data.npz', 
             X_train=X_train, X_val=X_val, 
             y_train=y_train, y_val=y_val)
    
    print(f"📊 Distribución en entrenamiento - Clase 0: {np.sum(y_train[:,0])}, Clase 1: {np.sum(y_train[:,1])}")
    print(f"📊 Distribución en validación - Clase 0: {np.sum(y_val[:,0])}, Clase 1: {np.sum(y_val[:,1])}")

if __name__ == "__main__":
    preprocess_data()