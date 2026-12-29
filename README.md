# Teoría de Wavelets y su Aplicación en el Procesamiento de Imágenes

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LuisCarpanchay/tesis-wavelets/blob/main/Tesis_Wavelets.ipynb)

Repositorio oficial del código fuente en Python y banco de imágenes digitales de la tesis de grado en **Licenciatura en Matemática** (Facultad de Ciencias Exactas, Universidad Nacional de Salta).

* **Autor:** Luis Carpanchay
* **Directoras:** Lic. Carina Reyes y Dra. Silvina Campos

---

## Ejecución rápida en línea (Google Colab, sin instalar nada)

Haga clic en el botón azul **«Open in Colab»** arriba para abrir `Tesis_Wavelets.ipynb`. El cuaderno ejecuta directamente los mismos módulos en Python descritos en el Capítulo 5 de la tesis y permite:

1. Verificar la **reconstrucción exacta sin cuantización** y la **anulación de polinomios constantes y lineales** hasta los bordes (momentos nulos $p=1$ en Haar y $p=2$ en Daubechies 2 con precondicionamiento CDV).
2. Reproducir paso a paso el ejemplo de la **submatriz testigo de $32 \times 32$** del Capítulo 5 (`analisis_mosaico_tesis.py`).
3. Comparar de forma interactiva **Haar vs. Daubechies 2** sobre cualquiera de las 9 imágenes del banco de pruebas (o subir una imagen propia), variando el tamaño de mosaico $T$ y los niveles $j_0$.
4. Reproducir la **Tabla 6.1** completa y las visualizaciones de escalones de Haar y rachas de ceros RLE (Figuras 6.1 y 6.2).

---

## Estructura modular del repositorio

Cada módulo implementa una etapa matemática independiente de la tesis:

```text
.
├── Tesis_Wavelets.ipynb        # Interfaz interactiva en Google Colab
├── main.py                     # Menú interactivo para ejecución local por consola
├── imagen_espacio_color.py     # Desplazamiento de nivel (-128/+128) y cambio RGB <-> YCbCr (ICT)
├── wavelet_haar.py             # Filtros y FWT-1D directa/inversa en la base de Haar (L = 2)
├── wavelet_db2.py              # Filtros de frontera y pre/poscondicionamiento CDV para Db2 (L = 4)
├── transformada_2d.py          # FWT-2D separable y cascada multirresolución por niveles
├── cuantizacion.py             # Cuantización vectorial ponderada con zona muerta por subbandas
├── codificacion_entropica.py   # Agrupamiento RLE y código óptimo de Huffman
├── procesamiento_mosaicos.py   # Compresión por mosaicos T x T y métricas (CR, MSE, PSNR, SSIM)
├── analisis_mosaico_tesis.py   # Generación de matrices LaTeX, figuras y evaluación global Cap. 5 y 6
├── requirements.txt            # Dependencias mínimas (numpy, pillow, matplotlib)
├── imagenes/                   # Banco de 9 imágenes de prueba (Tabla 6.1) + foto_prueba.png (Cap. 5)
└── README.md                   # Esta guía
```

## Banco de imágenes de prueba (`imagenes/`)

| Grupo | Imágenes |
| :--- | :--- |
| **Variaciones suaves (color)** | `lena.tiff`, `monarch.png`, `output1.png` |
| **Altas frecuencias y texturas densas** | `chicago.tif`, `louvre.tif`, `zebra.png` |
| **Bordes abruptos y regiones constantes** | `board.tif`, `code128.tiff`, `ruler.512.tiff` |
| **Fotografía testigo (Capítulo 5)** | `foto_prueba.png` |

## Ejecución local opcional

```bash
pip install -r requirements.txt
python main.py
```
