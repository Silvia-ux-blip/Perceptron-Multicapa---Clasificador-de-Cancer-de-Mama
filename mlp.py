import numpy as np

class MLP:
    def __init__(self, layer_sizes, learning_rate=0.001, activation='sigmoid', optimizer='sgd', dropout_rate=0.15):
        self.layer_sizes = layer_sizes
        self.learning_rate = learning_rate
        self.activation_fn = self._get_activation(activation)
        self.activation_derivative = self._get_activation_derivative(activation)
        self.optimizer = optimizer.lower()  # Asegurar minúsculas
        self.dropout_rate = dropout_rate
        
        # Verificación de la capa de salida
        assert layer_sizes[-1] == 2, "La última capa debe tener 2 neuronas para softmax"
        
        # Inicialización de pesos y biases
        self.weights = []
        self.biases = []
        for i in range(len(layer_sizes)-1):
            # Inicialización He uniform para capas ocultas
            limit = np.sqrt(6/layer_sizes[i]) if i < len(layer_sizes)-2 else np.sqrt(2/layer_sizes[i])
            self.weights.append(np.random.uniform(-limit, limit, (layer_sizes[i+1], layer_sizes[i])))
            self.biases.append(np.zeros((layer_sizes[i+1], 1)))
        
        # Inicialización para Adam
        if self.optimizer == 'adam':
            self._initialize_adam()
    
    def _initialize_adam(self):
        """Inicializa los buffers necesarios para el optimizador Adam"""
        self.m_weights = [np.zeros_like(w) for w in self.weights]
        self.v_weights = [np.zeros_like(w) for w in self.weights]
        self.m_biases = [np.zeros_like(b) for b in self.biases]
        self.v_biases = [np.zeros_like(b) for b in self.biases]
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.epsilon = 1e-8
        self.t = 0  # Contador de pasos

    def _get_activation(self, name):
        if name == 'sigmoid':
            return lambda x: 1 / (1 + np.exp(-x))
        elif name == 'relu':
            return lambda x: np.maximum(0, x)
        elif name == 'tanh':
            return lambda x: np.tanh(x)
        else:
            raise ValueError(f"Función de activación no soportada: {name}")
    
    def _get_activation_derivative(self, name):
        if name == 'sigmoid':
            return lambda x: x * (1 - x)
        elif name == 'relu':
            return lambda x: np.where(x > 0, 1, 0)
        elif name == 'tanh':
            return lambda x: 1 - x**2
        else:
            raise ValueError(f"Función de activación no soportada: {name}")

    def _softmax(self, x):
        # Estabilidad numérica
        exps = np.exp(x - np.max(x))
        return exps / np.sum(exps, axis=0, keepdims=True)

    def forward(self, x, training=True):
        """
    Propagación hacia adelante con Dropout (solo en capas ocultas)
    Args:
        x: Input
        training: Si es True, aplica dropout. Si es False (predicción), no lo aplica
    """
        activations = [x.reshape(-1, 1)]
        zs = []

        # Capas ocultas con dropout
        for i in range(len(self.weights)-1):  # Capas ocultas
            z = np.dot(self.weights[i], activations[-1]) + self.biases[i]
            a = self.activation_fn(z)

            # Aplicar dropout solo durante el entrenamiento y en capas ocultas
            if training and hasattr(self, 'dropout_rate') and self.dropout_rate > 0:
                mask = (np.random.rand(*a.shape) > self.dropout_rate) 
                a *= mask / (1 - self.dropout_rate)  # Escalamiento inverso

            zs.append(z)
            activations.append(a)

        # Última capa con softmax
        z = np.dot(self.weights[-1], activations[-1]) + self.biases[-1]
        a = self._softmax(z)
        zs.append(z)
        activations.append(a)
        
        return activations, zs
    
    def compute_mse(self, y_pred, y_true):
        """Calcula el Error Cuadrático Medio"""
        return np.mean((y_pred - y_true)**2)
    
    def compute_loss(self, y_pred, y_true, lambda_reg=0.0002):
        """Binary cross-entropy loss"""
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        cross_entropy = -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
        l2_penalty = sum(np.sum(w**2) for w in self.weights) * lambda_reg
        return cross_entropy + l2_penalty
    
    def backward(self, x, y, activations, zs):
        m = x.shape[0]
        y = y.reshape(-1, 1)
        
        # Gradientes
        dW = [np.zeros(w.shape) for w in self.weights]
        db = [np.zeros(b.shape) for b in self.biases]
        
        # Error en la capa de salida (softmax + cross-entropy tiene gradiente simple)
        delta = (activations[-1] - y)
        dW[-1] = np.dot(delta, activations[-2].T)
        db[-1] = delta
        
        # Backpropagation para capas ocultas
        for l in range(2, len(self.layer_sizes)):
            z = zs[-l]
            delta = np.dot(self.weights[-l+1].T, delta) * self.activation_derivative(activations[-l])
            dW[-l] = np.dot(delta, activations[-l-1].T)
            db[-l] = delta
        
        return dW, db
    
    def update_parameters(self, dW, db):
        if self.optimizer == 'adam':
            self.t += 1
            for i in range(len(self.weights)):
                # Actualización de pesos
                self.m_weights[i] = self.beta1*self.m_weights[i] + (1-self.beta1)*dW[i]
                self.v_weights[i] = self.beta2*self.v_weights[i] + (1-self.beta2)*(dW[i]**2)
                m_hat = self.m_weights[i]/(1 - self.beta1**self.t)
                v_hat = self.v_weights[i]/(1 - self.beta2**self.t)
                self.weights[i] -= self.learning_rate * m_hat/(np.sqrt(v_hat) + self.epsilon)
                
                # Actualización de biases
                self.m_biases[i] = self.beta1*self.m_biases[i] + (1-self.beta1)*db[i]
                self.v_biases[i] = self.beta2*self.v_biases[i] + (1-self.beta2)*(db[i]**2)
                m_hat_b = self.m_biases[i]/(1 - self.beta1**self.t)
                v_hat_b = self.v_biases[i]/(1 - self.beta2**self.t)
                self.biases[i] -= self.learning_rate * m_hat_b/(np.sqrt(v_hat_b) + self.epsilon)
        else:
            # SGD estándar
            for i in range(len(self.weights)):
                self.weights[i] -= self.learning_rate * dW[i]
                self.biases[i] -= self.learning_rate * db[i]
    
    def train(self, X_train, y_train, X_val, y_val, epochs=150, batch_size=8, patience=None):
        train_losses = []
        train_mses = []
        val_losses = []
        val_mses = []
        train_accs = []
        val_accs = []

            # Variables para Early Stopping
        best_val_loss = float('inf')
        best_weights = None
        best_biases = None
        best_epoch = 0
        epochs_no_improve = 0

        for epoch in range(epochs):
            epoch_train_loss = 0
            epoch_train_mse = 0
            correct_train = 0
            
            # Mini-batch gradient descent
            for i in range(0, len(X_train), batch_size):
                X_batch = X_train[i:i+batch_size]
                y_batch = y_train[i:i+batch_size]
                
                batch_loss = 0
                batch_mse = 0
                batch_dW = [np.zeros(w.shape) for w in self.weights]
                batch_db = [np.zeros(b.shape) for b in self.biases]
                
                for x, y in zip(X_batch, y_batch):
                    activations, zs = self.forward(x, training=True)
                    y_pred = activations[-1]
                    y_true = y.reshape(-1, 1)
                    
                    # Calcular perdida
                    loss = self.compute_loss(y_pred, y_true)
                    mse = self.compute_mse(y_pred, y_true)
                    
                    batch_loss += loss
                    batch_mse += mse
                    
                    # Calcular precisión
                    predicted_class = np.argmax(y_pred)
                    true_class = np.argmax(y)
                    correct_train += int(predicted_class == true_class)
                    
                    # Backpropagation
                    dW, db = self.backward(x, y_true, activations, zs)
                    for j in range(len(dW)):
                        batch_dW[j] += dW[j]
                        batch_db[j] += db[j]
                
                # Promedio gradientes del batch
                for j in range(len(batch_dW)):
                    batch_dW[j] /= len(X_batch)
                    batch_db[j] /= len(X_batch)
                
                # Actualizar pesos
                self.update_parameters(batch_dW, batch_db)
                epoch_train_loss += batch_loss
                epoch_train_mse += batch_mse
            
            # Calcular métricas de entrenamiento
            epoch_train_loss /= len(X_train)
            epoch_train_mse /= len(X_train)
            train_acc = correct_train / len(X_train)
            
            train_losses.append(epoch_train_loss)
            train_mses.append(epoch_train_mse)
            train_accs.append(train_acc)
            
            # Validación
            val_loss, val_mse, val_acc = self.evaluate(X_val, y_val)
            val_losses.append(val_loss)
            val_mses.append(val_mse)
            val_accs.append(val_acc)
            
            # Lógica de Early Stopping
            if patience is not None:
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_weights = [w.copy() for w in self.weights]  # Guardar mejores pesos
                    best_biases = [b.copy() for b in self.biases]    # Guardar mejores biases
                    best_epoch = epoch + 1 #Actualiza la mejor época
                    epochs_no_improve = 0
                    
                    activation_name = 'sigmoid'  # valor por defecto
                    if 'sigmoid' in str(self.activation_fn):
                        activation_name = 'sigmoid'
                    elif 'relu' in str(self.activation_fn):
                        activation_name = 'relu'
                    elif 'tanh' in str(self.activation_fn):
                        activation_name = 'tanh'
                    
                    # Guardar el mejor modelo directamente (sin crear instancia temporal)
                    self.save(f'best_model_epoch{best_epoch}_loss{best_val_loss:.4f}.npz')
                    print(f"\n💾 Modelo mejorado guardado (Época {best_epoch}, Loss: {best_val_loss:.4f})")
                else:
                    epochs_no_improve += 1
                    if epochs_no_improve >= patience:
                        print(f"\n⚠️ Early Stopping at epoch {epoch+1}! (Best Val Loss: {best_val_loss:.4f})")
                        # Restaurar los mejores pesos
                        self.weights = best_weights
                        self.biases = best_biases
                        break  # Salir del bucle de épocas
            
            # Mensaje de progreso
            print(f"Epoch {epoch+1:3d}/{epochs} | Loss: {epoch_train_loss:.4f} | Val Loss: {val_loss:.4f} | No improve: {epochs_no_improve}/{patience if patience is not None else 'N/A'}", end='\r')

        #renombrar el mejor modelo al finalizar el entrenamiento
        import os
        if os.path.exists('best_model_temp.npz'):
            os.rename('best_model_temp.npz', f'best_model_epoch{best_epoch}_loss{best_val_loss:.4f}.npz')
            print(f"\n🌟 Mejor modelo guardado como 'best_model_epoch{best_epoch}_loss{best_val_loss:.4f}.npz'")
            
        return train_losses, train_mses, val_losses, val_mses, train_accs, val_accs


    def evaluate(self, X, y):
        """
        Evalúa el modelo en los datos proporcionados
        Devuelve: loss promedio, MSE promedio y accuracy
        """
        total_loss = 0
        total_mse = 0
        correct = 0
        
        for x, y_true in zip(X, y):
            activations, _ = self.forward(x, training=False)
            y_pred = activations[-1]
            y_true = y_true.reshape(-1, 1)
            
            total_loss += self.compute_loss(y_pred, y_true)
            total_mse += self.compute_mse(y_pred, y_true)

            predicted_class = np.argmax(y_pred)
            true_class = np.argmax(y_true)
            correct += int(predicted_class == true_class)
        
        
        avg_loss = total_loss / len(X)
        avg_mse = total_mse / len(X)
        accuracy = correct / len(X)
        
        return avg_loss, avg_mse, accuracy
    
    def predict(self, X):
        predictions = []
        for x in X:
            activations, _ = self.forward(x, training=False)
            predictions.append(activations[-1])
        return np.array(predictions)
    
    def save(self, filename):
        """Guarda el modelo en un archivo .npz"""
        # Determinar el nombre de la función de activación
        activation_name = 'sigmoid'  # valor por defecto
        if self.activation_fn.__name__ == '<lambda>':
            # Si es una función lambda, necesitamos determinar qué tipo es
            if 'sigmoid' in str(self.activation_fn):
                activation_name = 'sigmoid'
            elif 'relu' in str(self.activation_fn):
                activation_name = 'relu'
            elif 'tanh' in str(self.activation_fn):
                activation_name = 'tanh'
        else:
            activation_name = self.activation_fn.__name__

        model_data = {
            'layer_sizes': np.array(self.layer_sizes),
            'learning_rate': np.array(self.learning_rate),
            'activation': np.array(activation_name)  # Guardamos el nombre como string
        }
        
        # Guardar pesos y biases
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            model_data[f'weight_{i}'] = w
            model_data[f'bias_{i}'] = b
        
        np.savez(filename, **model_data)

    @classmethod
    def load(cls, filename):
        """Carga un modelo desde archivo"""
        data = np.load(filename, allow_pickle=True)
        
        # Obtener parámetros básicos
        layer_sizes = list(data['layer_sizes'])
        learning_rate = data['learning_rate'].item()
        activation = str(data['activation'].item())  # Convertir a string seguro
        
        # Crear instancia del modelo
        mlp = cls(layer_sizes, learning_rate, activation)
        
        # Reconstruir pesos y biases
        mlp.weights = []
        mlp.biases = []
        i = 0
        while True:
            try:
                mlp.weights.append(data[f'weight_{i}'])
                mlp.biases.append(data[f'bias_{i}'])
                i += 1
            except KeyError:
                break
        
        return mlp