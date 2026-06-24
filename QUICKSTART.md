# 🚀 Quick Start Guide

Comienza con el proyecto MLP en 5 minutos.

## 1️⃣ Instalación

```bash
cd /path/to/Multilayer

# Crear entorno virtual (recomendado)
python3 -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate

# Instalar dependencias
pip install numpy pandas scikit-learn matplotlib seaborn
```

## 2️⃣ Preprocesamiento

```bash
python3 preprocesar.py
```

✅ Genera: `preprocessed_data.npz`

## 3️⃣ Entrenar Modelo

```bash
# Entrenamiento por defecto
python3 entrenar.py

# O personalizado
python3 entrenar.py --epochs 150 --batch_size 16 --lr 0.0065 --layers 24 24
```

✅ Genera: `mlp_model.npz`, `training_curves.png`

## 4️⃣ Predicción y Evaluación

```bash
python3 predecir.py
```

✅ Salida: Métricas y evaluación del modelo

## 📊 Parámetros Principales

```bash
--layers          24 24        # Neuronas en capas ocultas
--epochs          150          # Número de épocas
--batch_size      16           # Tamaño del batch
--lr              0.0065       # Learning rate
--activation      sigmoid      # Función: sigmoid, relu, tanh
--dropout         0.22         # Tasa de dropout
--patience        25           # Early stopping
```

## 🎯 Resultado Esperado

```
Test Accuracy: >97%
ROC AUC: >0.99
Test Loss: <0.05
```

## 📚 Más Información

Ver `README.md` para documentación completa.

## ✅ Verificación Rápida

```bash
# Ver estructura
ls -lh *.py *.md *.npz *.png

# Ver resultados
python3 predecir.py
```

---

**¡Listo para GitHub! 🎉**
