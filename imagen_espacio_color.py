import os
import math
import numpy as np
from PIL import Image


def cargar_imagen_para_mosaicos(ruta_imagen, tam_mosaico=64):
    """
    Fundamento en la tesis: Sección 5.1 (pág. 85) y Sección 5.7.1 (pág. 96).
    Verifica que tam_mosaico sea potencia de 2 (T = 2^P) y que las dimensiones
    de la imagen sean múltiplos exactos de T.
    """
    if tam_mosaico <= 0 or not math.log2(tam_mosaico).is_integer():
        raise ValueError(
            f"El tamaño de mosaico ({tam_mosaico}) debe ser una potencia de 2 (2^P)."
        )

    img = Image.open(ruta_imagen)
    if img.mode not in ('RGB', 'L'):
        img = img.convert('RGB')

    ancho, alto = img.size

    if ancho % tam_mosaico != 0 or alto % tam_mosaico != 0:
        raise ValueError(
            f"La dimensión de la imagen ({ancho}x{alto}) no es divisible "
            f"exactamente en mosaicos de {tam_mosaico}x{tam_mosaico}."
        )

    matriz_numpy = np.array(img, dtype=float)

    if len(matriz_numpy.shape) == 3:
        canales = [
            matriz_numpy[:, :, c].tolist() for c in range(matriz_numpy.shape[2])
        ]
        es_color = True
    else:
        canales = [matriz_numpy.tolist()]
        es_color = False

    return canales, es_color


def guardar_matriz_como_imagen(canales_reconstruidos, ruta_salida, es_color):
    if es_color:
        matriz_numpy = np.stack(canales_reconstruidos, axis=-1)
        mode = 'RGB'
    else:
        matriz_numpy = np.array(canales_reconstruidos[0])
        mode = 'L'

    matriz_numpy = np.clip(matriz_numpy, 0, 255)
    matriz_numpy = np.round(matriz_numpy).astype(np.uint8)

    img = Image.fromarray(matriz_numpy, mode=mode)
    img.save(ruta_salida)
    print(f"Imagen guardada exitosamente en: {ruta_salida}")


def rgb_a_ycbcr(canales_rgb):
    """
    Fundamento en la tesis: Sección 5.1.1, Ecuación (5.1) (pág. 86).
    """
    R = np.array(canales_rgb[0], dtype=float) - 128.0
    G = np.array(canales_rgb[1], dtype=float) - 128.0
    B = np.array(canales_rgb[2], dtype=float) - 128.0

    Y = 0.299 * R + 0.587 * G + 0.114 * B
    Cb = -0.169 * R - 0.331 * G + 0.500 * B
    Cr = 0.500 * R - 0.419 * G - 0.081 * B
    return [Y.tolist(), Cb.tolist(), Cr.tolist()]


def ycbcr_a_rgb(canales_ycbcr):
    """
    Fundamento en la tesis: Sección 5.1.1, Ecuación (5.2) (pág. 86).
    """
    Y = np.array(canales_ycbcr[0], dtype=float)
    Cb = np.array(canales_ycbcr[1], dtype=float)
    Cr = np.array(canales_ycbcr[2], dtype=float)

    R = Y + 1.402 * Cr + 128.0
    G = Y - 0.34413 * Cb - 0.71414 * Cr + 128.0
    B = Y + 1.772 * Cb + 128.0
    return [R.tolist(), G.tolist(), B.tolist()]


def guardar_descomposicion_canales_imagen(ruta_imagen, carpeta_salida):
    """
    Fundamento en la tesis: Sección 5.1.1, Ecuación (5.1) (pág. 86).
    Decisión de implementación: Guarda en 'carpeta_salida' una copia de la imagen
    original y las tres imágenes correspondientes a los canales Y (luminancia),
    Cb (crominancia azul) y Cr (crominancia roja) trasladados al rango [0, 255]
    mediante +128 para su visualización en el Capítulo 5, además de los canales R, G, B.
    """
    os.makedirs(carpeta_salida, exist_ok=True)
    img = Image.open(ruta_imagen)
    if img.mode != 'RGB':
        img = img.convert('RGB')

    ruta_orig = os.path.join(carpeta_salida, "imagen_original_color.png")
    img.save(ruta_orig)

    arr_rgb = np.array(img, dtype=float)
    canales_rgb = [arr_rgb[:, :, c].tolist() for c in range(3)]

    canales_ycbcr = rgb_a_ycbcr(canales_rgb)
    nombres_ycbcr = [
        "canal_Y_luminancia.png",
        "canal_Cb_crominancia.png",
        "canal_Cr_crominancia.png",
    ]
    for idx, nombre_arch in enumerate(nombres_ycbcr):
        matriz_vis = np.clip(
            np.round(np.array(canales_ycbcr[idx], dtype=float) + 128.0), 0, 255
        ).astype(np.uint8)
        ruta_canal = os.path.join(carpeta_salida, nombre_arch)
        Image.fromarray(matriz_vis, mode='L').save(ruta_canal)

    nombres_rgb = [
        "canal_R_rojo.png",
        "canal_G_verde.png",
        "canal_B_azul.png",
    ]
    for idx, nombre_arch in enumerate(nombres_rgb):
        matriz_color = np.zeros_like(arr_rgb, dtype=np.uint8)
        matriz_color[:, :, idx] = np.clip(
            np.round(arr_rgb[:, :, idx]), 0, 255
        ).astype(np.uint8)
        ruta_rgb = os.path.join(carpeta_salida, nombre_arch)
        Image.fromarray(matriz_color, mode='RGB').save(ruta_rgb)

    print(
        f"Imagen original y descomposición en canales (Y, Cb, Cr y R, G, B) guardadas en: {carpeta_salida}"
    )