# Teoría de Wavelets y su Aplicación en el Procesamiento de Imágenes

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LuisCarpanchay/tesis-wavelets/blob/main/Demo_Tesis_Wavelets.ipynb)

Repositorio complementario de la tesis de grado en **Licenciatura en Matemática** (Facultad de Ciencias Exactas, Universidad Nacional de Salta).

* **Autor:** Luis Carpanchay
* **Directoras:** Lic. Carina Reyes y Dra. Silvina Campos

---

## Ejecución rápida en línea (sin instalar nada)

Haga clic en el botón azul **«Open in Colab»** arriba (o abra directamente el archivo `Demo_Tesis_Wavelets.ipynb` en Google Colab) y ejecute las celdas en orden. El cuaderno descarga automáticamente los módulos en Python y el banco de imágenes, permitiendo:

1. Verificar la **reconstrucción exacta sin cuantización** y la **anulación de polinomios constantes y lineales** (momentos nulos $p=1$ en Haar y $p=2$ hasta los bordes en Daubechies 2 con precondicionamiento CDV).
2. Reproducir paso a paso el ejemplo de la **submatriz testigo de $32 \times 32$** del Capítulo 5 (matrices, porcentaje de ceros, pares RLE, entropía de Shannon y código óptimo de Huffman).
3. Evaluar de forma interactiva cualquiera de las **9 imágenes del banco de pruebas** (o subir una imagen propia), seleccionando el tamaño de mosaico $T \times T$ y los niveles $j_0$.
4. Reproducir la **Tabla 6.1** completa y las visualizaciones de escalones de Haar y rachas de ceros RLE (Figuras 6.1 y 6.2).

---

## Estructura del repositorio

```text
.
├── Demo_Tesis_Wavelets.ipynb   # Cuaderno interactivo para Google Colab
├── motor_wavelets.py           # Implementación modular exacta de los Capítulos 5 y 6
├── requirements.txt            # Dependencias mínimas (numpy, pillow, matplotlib)
├── imagenes/                   # Banco de 9 imágenes de prueba (Tabla 6.1) + foto del Cap. 5
└── README.md                   # Esta guía
```

## Banco de imágenes de prueba (`imagenes/`)

| Grupo | Imágenes |
| :--- | :--- |
| **Variaciones suaves (color)** | `lena.tiff`, `monarch.png`, `output1.png` |
| **Altas frecuencias y texturas densas** | `chicago.tif`, `louvre.tif`, `zebra.png` |
| **Bordes abruptos y regiones constantes** | `board.tif`, `code128.tiff`, `ruler.512.tiff` |

## Ejecución local opcional

```bash
pip install -r requirements.txt
jupyter notebook Demo_Tesis_Wavelets.ipynb
```
