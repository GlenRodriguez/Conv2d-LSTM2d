# Predicción de la siguiente vista con CNN y ConvLSTM2D

Dadas cuatro imágenes de un objeto mientras gira, el modelo predice la quinta vista. El ejemplo usa TensorFlow y Keras con imágenes RGB de **128 × 128 píxeles**.

[Ver el notebook Generative01.ipynb](Generative01.ipynb)

## Datos y evaluación

[COIL-100, de Columbia University](https://www.cs.columbia.edu/CAVE/software/softlib/coil-100.php), contiene 100 objetos fotografiados cada 5° en una vuelta completa, con 72 vistas por objeto. El notebook reserva **10 objetos al azar para validación** y usa los otros 90 para entrenamiento. Construye 36 secuencias por objeto en la configuración de ejemplo. Con la colección completa, son **3 240 secuencias de entrenamiento y 360 de validación**.

Cada secuencia mantiene el mismo paso angular entre sus vistas y vuelve a 0° al completar la vuelta. Se sortean el ángulo inicial y el paso. El notebook compara la vista predicha con la real, muestra un mapa de diferencia absoluta y registra MSE y MAE.

## Arquitectura

1. Capas `Conv2D` y de agrupación aplicadas a cada vista con `TimeDistributed`.
2. Una capa `ConvLSTM2D` que resume la secuencia y conserva la estructura espacial.
3. Un decodificador convolucional que recupera la resolución y predice la imagen RGB.

El ejemplo entrena con una pérdida que combina el **error cuadrático medio (MSE)** y una penalización por diferencias en los gradientes espaciales, con peso de 0,1. Esa penalización busca conservar bordes y detalles. `build_model(use_combined_loss=False)` permite probar con MSE.

## Cómo ejecutarlo

1. Instala las dependencias en tu entorno de Python.

   ```bash
   python -m pip install jupyter tensorflow numpy opencv-python-headless scikit-learn matplotlib
   ```

2. Descarga y descomprime las imágenes procesadas de COIL-100. Coloca los PNG en `./coil-100` o ajusta `data_path` para que apunte a la carpeta que contiene archivos como `obj1__0.png`.
3. Abre [Generative01.ipynb](Generative01.ipynb) en Jupyter y ejecuta las celdas en orden. Las últimas celdas muestran ejemplos de objetos de validación y de entrenamiento.
