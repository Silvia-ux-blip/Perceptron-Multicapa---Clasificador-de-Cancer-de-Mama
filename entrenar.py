import numpy as np
import matplotlib.pyplot as plt
from mlp import MLP
import argparse
import os
import glob

def load_data():
    data = np.load('preprocessed_data.npz')
    return data['X_train'], data['y_train'], data['X_val'], data['y_val']

def plot_training_curves(train_loss, train_mse, val_loss, val_mse, train_acc, val_acc):
    plt.figure(figsize=(15, 5))
    
    # Gráfico de Pérdida
    plt.subplot(1, 3, 1)
    plt.plot(train_loss, label='Train Loss')
    plt.plot(val_loss, label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # Gráfico de MSE
    plt.subplot(1, 3, 2)
    plt.plot(train_mse, label='Train MSE')
    plt.plot(val_mse, label='Validation MSE')
    plt.title('Training and Validation MSE')
    plt.xlabel('Epoch')
    plt.ylabel('MSE')
    plt.legend()
    
    # Gráfico de Precisión
    plt.subplot(1, 3, 3)
    plt.plot(train_acc, label='Train Accuracy')
    plt.plot(val_acc, label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('training_curves.png')
    plt.close()

def parse_args():
    parser = argparse.ArgumentParser(description='Entrenar red neuronal')
    
    parser.add_argument('--layers', nargs='+', type=int, default=[24, 24],
                      help='Número de neuronas en cada capa oculta (ej: 24 24)')
    parser.add_argument('--lr', type=float, default=0.0065,
                      help='Tasa de aprendizaje (default: 0.0065)')
    parser.add_argument('--epochs', type=int, default=150,
                      help='Número de épocas (default: 150)')
    parser.add_argument('--batch_size', type=int, default=16,
                      help='Tamaño del batch (default: 16)')
    parser.add_argument('--activation', type=str, default='sigmoid',
                      choices=['sigmoid', 'relu', 'tanh'],
                      help='Función de activación (default: sigmoid)')
    parser.add_argument('--output_size', type=int, default=2,
                      help='Tamaño de la capa de salida (default: 2)')
    parser.add_argument('--dropout', type=float, default=0.22,
                      help='Tasa de dropout (default: 0.22)')
    parser.add_argument('--patience', type=int, default=25,
                      help='Paciencia para early stopping (default: 25)')
    
    return parser.parse_args()

def main():
    args = parse_args()

    # Eliminar modelos de épocas anteriores
    for file in glob.glob('best_model_epoch*.npz'):
        try:
            os.remove(file)
            print(f"🗑️ Eliminado modelo anterior: {file}")
        except:
            pass

    # Cargar datos
    X_train, y_train, X_val, y_val = load_data()
    
    # Crear modelo con los argumentos de CLI
    mlp = MLP(layer_sizes=[X_train.shape[1]] + args.layers + [args.output_size], 
              learning_rate=args.lr,
              activation=args.activation,
              optimizer='adam',
              dropout_rate=args.dropout)
    
    # Entrenar
    train_loss, train_mse, val_loss, val_mse, train_acc, val_acc = mlp.train(
        X_train, y_train, 
        X_val, y_val,
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience
    )
    # Guardar modelo
    mlp.save('mlp_model.npz')

    if os.path.exists('best_model_temp.npz'):
        
        # Renombrar el mejor modelo actual
        best_epoch = np.argmin(val_loss) + 1
        best_loss = min(val_loss)
        new_filename = f'best_model_epoch{best_epoch}_loss{best_loss:.4f}.npz'
        os.rename('best_model_temp.npz', new_filename)
        print(f"🌟 Mejor modelo: '{new_filename}'")


    # Graficar curvas (ahora con MSE)
    plot_training_curves(train_loss, train_mse, val_loss, val_mse, train_acc, val_acc)
    
    print("✅ Modelo entrenado y guardado como 'mlp_model.npz'")
    print("📈 Gráficas de entrenamiento guardadas como 'training_curves.png'")
    print(f"Resultados finales - MSE Train: {train_mse[-1]:.4f}, Val: {val_mse[-1]:.4f}")
    print(f"Configuración usada: Capas {args.layers}, LR {args.lr}, Épocas {args.epochs}, Batch {args.batch_size}, Activación {args.activation}")

if __name__ == "__main__":
    main()