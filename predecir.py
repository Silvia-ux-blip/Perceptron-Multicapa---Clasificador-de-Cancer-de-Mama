import numpy as np
from mlp import MLP
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import seaborn as sns
import matplotlib.pyplot as plt

def load_data():
    data = np.load('preprocessed_data.npz')
    return data['X_val'], data['y_val']

def main():
    # Cargar datos y modelo
    X_test, y_test = load_data()
    mlp = MLP.load('mlp_model.npz')

    # Convertir one-hot a labels para las verdaderas clases
    y_true_labels = np.argmax(y_test, axis=1)

    # Evaluación en test
    test_loss, test_mse, test_acc = mlp.evaluate(X_test, y_test)
    print(f"\n🔍 Resultados de evaluación:")
    print(f"Test Loss (BCE): {test_loss:.4f}")
    print(f"Test MSE: {test_mse:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")
    
    # Predicciones
    y_probabilities = []  # Todas las probabilidades del softmax
    y_pred_labels = []
    for x in X_test:
        activations, _ = mlp.forward(x, training=False)
        y_probabilities.append(activations[-1].flatten())  # [prob_clase0, prob_clase1]
        y_pred_labels.append(np.argmax(activations[-1]))
    
    y_probabilities = np.array(y_probabilities)
    y_pred_labels = np.array(y_pred_labels)
    y_scores = y_probabilities[:, 1]  # Probabilidad clase positiva

    # Métricas
    try:
        roc_auc = roc_auc_score(y_true_labels, y_scores)
        print(f"ROC AUC Score: {roc_auc:.4f}")
    except Exception as e:
        print(f"No se pudo calcular ROC AUC: {str(e)}")
    
    # Reporte de clasificación
    print("\n📊 Classification Report:")
    print(classification_report(y_true_labels, y_pred_labels, 
                              target_names=['Benigno', 'Maligno'],
                              digits=4))
    
    # Matriz de confusión
    cm = confusion_matrix(y_true_labels, y_pred_labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Benigno', 'Maligno'], 
                yticklabels=['Benigno', 'Maligno'],
                annot_kws={"size": 16})
    plt.title("Matriz de Confusión", fontsize=14)
    #plt.ylabel('Etiqueta Real', fontsize=12)
    #plt.xlabel('Etiqueta Predicha', fontsize=12)
    #plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    plt.close()
    
    print("\n🔹 Distribución de probabilidades Softmax (5 primeras muestras):")
    print("       [Benigno, Maligno]")
    for i, prob in enumerate(y_probabilities[:5]):
        print(f"Muestra {i+1}: [{prob[0]:.4f}, {prob[1]:.4f}] → Clase: {'Benigno' if prob[0] > prob[1] else 'Maligno'}")

if __name__ == "__main__":
    main()