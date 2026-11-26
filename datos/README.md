# Carpeta de datos

Coloca aquí los archivos CSV antes de entrenar:

```
datos/
├── train.csv    ← conjunto de entrenamiento (columnas: text, label)
└── test.csv     ← conjunto de prueba       (columnas: text, label)
```

## Origen de los datos

**Dataset:** [Gabrielaz/spamspa](https://huggingface.co/datasets/Gabrielaz/spamspa)  
**Columnas:** `text` (texto del SMS) | `label` (0 = ham, 1 = spam)

## ¿Cómo obtenerlos?

Los archivos `train.csv` y `test.csv` fueron descargados de HuggingFace
y son los mismos que se usaron en el notebook de experimentación.

> Esta carpeta está vacía en el repositorio para no subir datos sensibles.
> Los CSV no se incluyen en git (ver .gitignore si necesitas excluirlos).
