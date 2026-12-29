import os
import math
from collections import Counter
import numpy as np
from PIL import Image

from imagen_espacio_color import (
    cargar_imagen_para_mosaicos,
    rgb_a_ycbcr,
    ycbcr_a_rgb,
)
from wavelet_haar import filtros_haar
from wavelet_db2 import parametros_db2
from transformada_2d import (
    calcular_niveles_maximos,
    descomposicion_por_niveles_2d,
    reconstruccion_por_niveles_2d,
)
from cuantizacion import (
    PesosPorDefectoLuminancia,
    configurar_parametros_cuantizacion,
    cuantizacion_ponderada,
    descuantizacion_ponderada,
)
from codificacion_entropica import (
    codificacion_rle,
    codificacion_huffman,
)
from procesamiento_mosaicos import (
    comprimir_canal_por_mosaicos,
    descomprimir_canal_por_mosaicos,
    calcular_metricas,
)

# Compatibilidad con versiones nuevas y anteriores de Pillow
_RESAMPLE_LANCZOS = getattr(Image, 'Resampling', Image).LANCZOS
_RESAMPLE_NEAREST = getattr(Image, 'Resampling', Image).NEAREST

# Configuración fija para el análisis paso a paso del Capítulo 5
SALTO_GRILLA_CAP5 = 64
TAM_SUBMATRIZ_CAP5 = 32
NIVELES_CAP5 = 3

OPCIONES_DETALLE_NIVEL1 = {
    '1': (0, 'cH_1', 'detalle horizontal'),
    '2': (1, 'cV_1', 'detalle vertical'),
    '3': (2, 'cD_1', 'detalle diagonal'),
}


def _guardar_png_optimizado(pil_img, ruta_salida, max_lado=960):
    """
    Redimensiona la imagen solo si excede max_lado píxeles en su lado mayor
    y la guarda en PNG liviano (compress_level=6) para acelerar Python y pdflatex.
    """
    ancho, alto = pil_img.size
    mayor = max(ancho, alto)
    if max_lado is not None and mayor > max_lado:
        escala = max_lado / float(mayor)
        nuevo_tam = (
            max(1, int(round(ancho * escala))),
            max(1, int(round(alto * escala))),
        )
        pil_img = pil_img.resize(nuevo_tam, resample=_RESAMPLE_LANCZOS)
    pil_img.save(ruta_salida, format='PNG', compress_level=6)


def ensamblar_matriz_coeficientes_2d(coeficientes):
    """
    Ensambla una lista jerárquica [cA, (cH_k, cV_k, cD_k), ...] en una única
    matriz cuadrada 2D para su visualización matricial.
    """
    actual = np.array(coeficientes[0], dtype=float)
    for detalles in coeficientes[1:]:
        cH = np.array(detalles[0], dtype=float)
        cV = np.array(detalles[1], dtype=float)
        cD = np.array(detalles[2], dtype=float)
        sup = np.hstack((actual, cH))
        inf = np.hstack((cV, cD))
        actual = np.vstack((sup, inf))
    return actual


# =========================================================================
# OPERADORES VECTORIZADOS PARA VISUALIZACIÓN DE LA IMAGEN COMPLETA
# (Opciones 5 y 6 de main.py: canales YCbCr y niveles 1, 2 y 3 en 64x64)
# =========================================================================

def _dwt_haar_1d_eje(arr, h, g):
    pares = arr[..., 0::2]
    impares = arr[..., 1::2]
    a = h[0] * impares + h[1] * pares
    d = g[0] * impares + g[1] * pares
    return a, d


def _precond_db2_1d_eje(arr, params_db2):
    A_izq, A_der = params_db2[6], params_db2[8]
    out = arr.copy()
    out[..., 0] = A_izq[0][0] * arr[..., 0] + A_izq[0][1] * arr[..., 1]
    out[..., 1] = A_izq[1][0] * arr[..., 0] + A_izq[1][1] * arr[..., 1]
    out[..., -2] = A_der[0][0] * arr[..., -2] + A_der[0][1] * arr[..., -1]
    out[..., -1] = A_der[1][0] * arr[..., -2] + A_der[1][1] * arr[..., -1]
    return out


def _dwt_db2_1d_eje(arr, params_db2):
    m0_int, g_int, H_izq, G_izq, H_der, G_der = params_db2[:6]
    N = arr.shape[-1]
    mitad = N // 2
    a = np.zeros(arr.shape[:-1] + (mitad,), dtype=float)
    d = np.zeros(arr.shape[:-1] + (mitad,), dtype=float)

    izq = arr[..., :5]
    a[..., 0] = np.tensordot(izq, H_izq[0], axes=([-1], [0]))
    a[..., 1] = np.tensordot(izq, H_izq[1], axes=([-1], [0]))
    d[..., 0] = np.tensordot(izq, G_izq[0], axes=([-1], [0]))
    d[..., 1] = np.tensordot(izq, G_izq[1], axes=([-1], [0]))

    if mitad > 4:
        s0 = arr[..., 3 : N - 5 : 2]
        s1 = arr[..., 4 : N - 4 : 2]
        s2 = arr[..., 5 : N - 3 : 2]
        s3 = arr[..., 6 : N - 2 : 2]
        a[..., 2 : mitad - 2] = (
            m0_int[0] * s0 + m0_int[1] * s1 + m0_int[2] * s2 + m0_int[3] * s3
        )
        d[..., 2 : mitad - 2] = (
            g_int[0] * s0 + g_int[1] * s1 + g_int[2] * s2 + g_int[3] * s3
        )

    der = arr[..., -5:]
    a[..., -2] = np.tensordot(der, H_der[0], axes=([-1], [0]))
    a[..., -1] = np.tensordot(der, H_der[1], axes=([-1], [0]))
    d[..., -2] = np.tensordot(der, G_der[0], axes=([-1], [0]))
    d[..., -1] = np.tensordot(der, G_der[1], axes=([-1], [0]))
    return a, d


def _dwt_2d_rapida_historia_niveles(
    matriz_np, niveles, familia, parametros, precondicionar=True
):
    aprox = np.array(matriz_np, dtype=float)
    if familia == 'db2' and precondicionar:
        aprox = _precond_db2_1d_eje(aprox, parametros)
        aprox = _precond_db2_1d_eje(aprox.T, parametros).T

    historia = []
    detalles_acum = []
    for _ in range(niveles):
        if familia == 'haar':
            h, g = parametros
            a_f, d_f = _dwt_haar_1d_eje(aprox, h, g)
            cA, cV = _dwt_haar_1d_eje(a_f.T, h, g)
            cH, cD = _dwt_haar_1d_eje(d_f.T, h, g)
        else:
            a_f, d_f = _dwt_db2_1d_eje(aprox, parametros)
            cA, cV = _dwt_db2_1d_eje(a_f.T, parametros)
            cH, cD = _dwt_db2_1d_eje(d_f.T, parametros)

        cA, cH, cV, cD = cA.T, cH.T, cV.T, cD.T
        detalles_acum.insert(0, (cH, cV, cD))
        aprox = cA
        historia.append([aprox] + list(detalles_acum))
    return historia


def _normalizar_subbanda_aprox_rgb(bloques_rgb, niveles):
    """Restituye la subbanda de aproximación cA a su escala natural de color [0, 255]."""
    arr = np.stack(bloques_rgb, axis=-1) / (2.0 ** niveles) + 128.0
    return np.clip(arr, 0.0, 255.0)


def _normalizar_subbanda_detalle_rgb(bloques_rgb, percentil=98.0):
    """
    Normaliza una subbanda de detalle (cH_j, cV_j o cD_j) con su propia escala
    independiente centrada en gris neutro (128, 128, 128), usando el mismo factor
    de escala para sus 3 canales RGB para preservar el matiz real de los bordes.
    """
    arr = np.stack(bloques_rgb, axis=-1)
    escala = float(np.percentile(np.abs(arr), percentil))
    if escala < 1e-9:
        escala = float(np.max(np.abs(arr)))
    if escala > 1e-9:
        norm = 128.0 + 127.0 * (arr / escala)
    else:
        norm = np.full_like(arr, 128.0)
    return np.clip(norm, 0.0, 255.0)


def _ensamblar_subbandas_visual_rgb(hists_rgb, idx_nivel):
    """
    Ensambla la descomposición en color asignando una escala independiente a
    cada cuadrante (cA, cH_j, cV_j, cD_j) con líneas divisorias visibles.
    """
    niveles = idx_nivel + 1
    actual = _normalizar_subbanda_aprox_rgb(
        [hists_rgb[c][idx_nivel][0] for c in range(3)], niveles
    )
    total_h = actual.shape[0] * (2 ** niveles)
    total_w = actual.shape[1] * (2 ** niveles)
    grosor_base = max(2, min(total_h, total_w) // 250)

    for k in range(1, niveles + 1):
        cH_vis = _normalizar_subbanda_detalle_rgb(
            [hists_rgb[c][idx_nivel][k][0] for c in range(3)]
        )
        cV_vis = _normalizar_subbanda_detalle_rgb(
            [hists_rgb[c][idx_nivel][k][1] for c in range(3)]
        )
        cD_vis = _normalizar_subbanda_detalle_rgb(
            [hists_rgb[c][idx_nivel][k][2] for c in range(3)]
        )
        g = min(
            grosor_base,
            max(1, actual.shape[0] // 8),
            max(1, actual.shape[1] // 8),
        )
        actual[:, -g:, :] = 255.0
        actual[-g:, :, :] = 255.0
        cH_vis[-g:, :, :] = 255.0
        cV_vis[:, -g:, :] = 255.0
        actual = np.vstack(
            (np.hstack((actual, cH_vis)), np.hstack((cV_vis, cD_vis)))
        )

    return np.round(actual).astype(np.uint8)


def _normalizar_subbanda_detalle_gris(bloque, percentil=98.0):
    arr = np.array(bloque, dtype=float)
    escala = float(np.percentile(np.abs(arr), percentil))
    if escala < 1e-9:
        escala = float(np.max(np.abs(arr)))
    if escala > 1e-9:
        norm = 128.0 + 127.0 * (arr / escala)
    else:
        norm = np.full_like(arr, 128.0)
    return np.clip(norm, 0.0, 255.0)


def _ensamblar_subbandas_visual_gris(coeficientes):
    niveles = len(coeficientes) - 1
    actual = np.clip(
        np.array(coeficientes[0], dtype=float) / (2.0 ** niveles) + 128.0,
        0.0,
        255.0,
    )
    total_h = actual.shape[0] * (2 ** niveles)
    total_w = actual.shape[1] * (2 ** niveles)
    grosor_base = max(2, min(total_h, total_w) // 250)

    for detalles in coeficientes[1:]:
        cH_vis = _normalizar_subbanda_detalle_gris(detalles[0])
        cV_vis = _normalizar_subbanda_detalle_gris(detalles[1])
        cD_vis = _normalizar_subbanda_detalle_gris(detalles[2])

        g = min(
            grosor_base,
            max(1, actual.shape[0] // 8),
            max(1, actual.shape[1] // 8),
        )
        actual[:, -g:] = 255.0
        actual[-g:, :] = 255.0
        cH_vis[-g:, :] = 255.0
        cV_vis[:, -g:] = 255.0
        actual = np.vstack(
            (np.hstack((actual, cH_vis)), np.hstack((cV_vis, cD_vis)))
        )

    return np.round(actual).astype(np.uint8)


def guardar_canales_ycbcr_tesis(ruta_imagen, carpeta_salida, max_lado=960):
    """
    Opción 5 de main.py: guarda la imagen original y las componentes Y, Cb y Cr
    tanto en color (aplicando la ICT inversa con las otras dos componentes en 0)
    como en escala de grises.
    """
    os.makedirs(carpeta_salida, exist_ok=True)
    with Image.open(ruta_imagen) as img:
        img_rgb = img if img.mode == 'RGB' else img.convert('RGB')
        w, h = img_rgb.size
        if max(w, h) > max_lado:
            esc = max_lado / float(max(w, h))
            img_rgb = img_rgb.resize(
                (max(1, int(round(w * esc))), max(1, int(round(h * esc)))),
                resample=_RESAMPLE_LANCZOS,
            )
        else:
            img_rgb = img_rgb.copy()

    img_rgb.save(
        os.path.join(carpeta_salida, "imagen_original_color.png"),
        format='PNG',
        compress_level=6,
    )
    arr = np.array(img_rgb, dtype=float) - 128.0
    R, G, B = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    Y = 0.299 * R + 0.587 * G + 0.114 * B
    Cb = -0.169 * R - 0.331 * G + 0.500 * B
    Cr = 0.500 * R - 0.419 * G - 0.081 * B

    # 1. Versiones en escala de grises
    Y_u8 = np.clip(np.round(Y + 128.0), 0, 255).astype(np.uint8)
    Cb_g8 = np.clip(np.round(Cb + 128.0), 0, 255).astype(np.uint8)
    Cr_g8 = np.clip(np.round(Cr + 128.0), 0, 255).astype(np.uint8)

    Image.fromarray(Y_u8, mode='L').save(
        os.path.join(carpeta_salida, "canal_Y_luminancia.png"),
        format='PNG',
        compress_level=6,
    )
    Image.fromarray(Cb_g8, mode='L').save(
        os.path.join(carpeta_salida, "canal_Cb_crominancia_gris.png"),
        format='PNG',
        compress_level=6,
    )
    Image.fromarray(Cr_g8, mode='L').save(
        os.path.join(carpeta_salida, "canal_Cr_crominancia_gris.png"),
        format='PNG',
        compress_level=6,
    )

    # 2. Versiones en color: (0, Cb, 0) y (0, 0, Cr) mediante la ICT inversa
    neutro = np.full_like(Y, 128.0)
    cb_color = np.stack(
        [
            neutro,
            np.clip(np.round(-0.34413 * Cb + 128.0), 0, 255),
            np.clip(np.round(1.772 * Cb + 128.0), 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)

    cr_color = np.stack(
        [
            np.clip(np.round(1.402 * Cr + 128.0), 0, 255),
            np.clip(np.round(-0.71414 * Cr + 128.0), 0, 255),
            neutro,
        ],
        axis=-1,
    ).astype(np.uint8)

    Image.fromarray(cb_color, mode='RGB').save(
        os.path.join(carpeta_salida, "canal_Cb_crominancia.png"),
        format='PNG',
        compress_level=6,
    )
    Image.fromarray(cr_color, mode='RGB').save(
        os.path.join(carpeta_salida, "canal_Cr_crominancia.png"),
        format='PNG',
        compress_level=6,
    )
    print(
        f"-> Canales YCbCr (en color y en escala de grises) guardados en: {carpeta_salida}"
    )


def guardar_niveles_descomposicion_imagen(
    ruta_imagen, carpeta_salida, tam_mosaico=64, max_lado=1024
):
    """
    Opción 6 de main.py: ajusta automáticamente las dimensiones a múltiplos de
    tam_mosaico (64x64) y guarda los niveles de descomposición 1, 2 y 3 sobre
    la imagen completa para Haar y Daubechies 2 (en color y en escala de grises),
    asignando a cada subbanda (aproximación y detalles) su propia escala independiente.
    """
    os.makedirs(carpeta_salida, exist_ok=True)
    with Image.open(ruta_imagen) as img:
        if img.mode not in ('RGB', 'L'):
            img = img.convert('RGB')
        w, h = img.size
        w_64 = (w // tam_mosaico) * tam_mosaico
        h_64 = (h // tam_mosaico) * tam_mosaico
        if w_64 < tam_mosaico or h_64 < tam_mosaico:
            raise ValueError(
                f"La imagen ({w}x{h}) es menor que el tamaño de mosaico {tam_mosaico}x{tam_mosaico}."
            )
        img_ok = (
            img.crop((0, 0, w_64, h_64))
            if (w_64 != w or h_64 != h)
            else img.copy()
        )

        # Redimensiona a un múltiplo de 64 <= max_lado para nitidez en PDF y compilación rápida
        if max(w_64, h_64) > max_lado:
            esc = max_lado / float(max(w_64, h_64))
            nw = max(
                tam_mosaico,
                (int(round(w_64 * esc)) // tam_mosaico) * tam_mosaico,
            )
            nh = max(
                tam_mosaico,
                (int(round(h_64 * esc)) // tam_mosaico) * tam_mosaico,
            )
            img_vis = img_ok.resize((nw, nh), resample=_RESAMPLE_LANCZOS)
        else:
            img_vis = img_ok
            nw, nh = w_64, h_64

    es_color = img_vis.mode == 'RGB'
    arr_gris = (
        np.array(
            img_vis if img_vis.mode == 'L' else img_vis.convert('L'),
            dtype=float,
        )
        - 128.0
    )
    arr_rgb = np.array(img_vis, dtype=float) - 128.0 if es_color else None

    sufijos = {1: '1nivel', 2: '2niveles', 3: '3niveles'}
    for fam, params, pre in [
        ('haar', filtros_haar(), False),
        ('db2', parametros_db2(), True),
    ]:
        hist_gris = _dwt_2d_rapida_historia_niveles(
            arr_gris, 3, fam, params, precondicionar=pre
        )
        hists_rgb = (
            [
                _dwt_2d_rapida_historia_niveles(
                    arr_rgb[:, :, c], 3, fam, params, precondicionar=pre
                )
                for c in range(3)
            ]
            if es_color
            else None
        )
        for niv in (1, 2, 3):
            suf = sufijos[niv]
            vis_gris = _ensamblar_subbandas_visual_gris(hist_gris[niv - 1])
            if es_color:
                vis_rgb = _ensamblar_subbandas_visual_rgb(hists_rgb, niv - 1)
                Image.fromarray(vis_rgb, mode='RGB').save(
                    os.path.join(
                        carpeta_salida,
                        f"transformada_subbandas_{fam}_{suf}.png",
                    ),
                    format='PNG',
                    compress_level=6,
                )
                Image.fromarray(vis_gris, mode='L').save(
                    os.path.join(
                        carpeta_salida,
                        f"transformada_subbandas_{fam}_{suf}_gris.png",
                    ),
                    format='PNG',
                    compress_level=6,
                )
            else:
                Image.fromarray(vis_gris, mode='L').save(
                    os.path.join(
                        carpeta_salida,
                        f"transformada_subbandas_{fam}_{suf}.png",
                    ),
                    format='PNG',
                    compress_level=6,
                )

    print(
        f"-> Descomposiciones de 1, 2 y 3 niveles (Haar y DB2, múltiplo de {tam_mosaico}x{tam_mosaico}, {nw}x{nh}) guardadas en: {carpeta_salida}"
    )


# =========================================================================
# EXPORTACIÓN DE MATRICES, TABLA RLE-HUFFMAN Y VARIABLES (CAPÍTULO 5)
# Trabaja únicamente sobre la submatriz 32x32 en 3 niveles (salto 64x64).
# =========================================================================

def matriz_32x32_truncada_a_latex(matriz_32x32, n_mostrar=16, es_entero=True):
    r"""
    Toma una matriz de 32x32 (espacial original, centrada o reconstruida) y
    genera su vista truncada en LaTeX mostrando las primeras n_mostrar x n_mostrar
    entradas (16x16) acompañadas de puntos suspensivos en las tres direcciones:
      - \cdots al final de cada fila,
      - \vdots al final de cada columna,
      - \ddots en la esquina inferior derecha.
    """
    arr = np.array(matriz_32x32, dtype=float)
    bs = chr(92)
    salto = " " + bs + bs
    espec_col = "c" * (n_mostrar + 1)

    lineas = [
        bs + "resizebox{" + bs + "textwidth}{!}{$%",
        "\t" + bs + "left[ " + bs + "begin{array}{" + espec_col + "}",
    ]

    for r in range(n_mostrar):
        celdas = []
        for c in range(n_mostrar):
            val = float(arr[r, c])
            if es_entero:
                celdas.append(str(int(round(val))))
            else:
                if abs(val) < 0.005:
                    val = 0.0
                celdas.append(f"{val:.2f}")
        celdas.append(bs + "cdots")
        lineas.append("\t\t" + " & ".join(celdas) + salto)

    fila_puntos = [bs + "vdots"] * n_mostrar + [bs + "ddots"]
    lineas.append("\t\t" + " & ".join(fila_puntos) + salto)

    lineas.append("\t" + bs + "end{array} " + bs + "right]")
    lineas.append("$}%")
    return "\n".join(lineas)


def matriz_16x16_subbandas_cap5(matriz_16x16, niveles=0, es_entero=True):
    r"""
    Genera una matriz LaTeX de 16x16 con divisiones de subbandas opcionales:
      - niveles = 0: bloque de 16x16 sin divisiones internas (cA_1 o detalle de nivel 1).
      - niveles = 1: división en cuatro cuadrantes de 8x8.
      - niveles = 2: descomposición recursiva de 2 niveles adicionales sobre cA_1
                     (4x4 para V_3 y W_3, y 8x8 para W_2).
    """
    arr = np.array(matriz_16x16, dtype=float)
    bs = chr(92)
    salto = " " + bs + bs

    if niveles == 1:
        espec_col = "c" * 8 + "|" + "c" * 8
    else:
        espec_col = "c" * 16

    lineas = [
        bs + "resizebox{" + bs + "textwidth}{!}{$%",
        "\t" + bs + "left[ " + bs + "begin{array}{" + espec_col + "}",
    ]

    for r in range(16):
        celdas = []
        for c in range(16):
            val = float(arr[r, c])
            if es_entero:
                val_str = str(int(round(val)))
            else:
                if abs(val) < 0.005:
                    val = 0.0
                val_str = f"{val:.2f}"

            if niveles == 2:
                if r < 8 and c in (3, 7):
                    val_str = bs + "multicolumn{1}{c|}{" + val_str + "}"
                elif r >= 8 and c == 7:
                    val_str = bs + "multicolumn{1}{c|}{" + val_str + "}"
            celdas.append(val_str)

        lineas.append("\t\t" + " & ".join(celdas) + salto)

        if niveles == 1 and r == 7:
            lineas.append("\t\t" + bs + "hline")
        elif niveles == 2:
            if r == 3:
                lineas.append("\t\t" + bs + "cline{1-8}")
            elif r == 7:
                lineas.append("\t\t" + bs + "hline")

    lineas.append("\t" + bs + "end{array} " + bs + "right]")
    lineas.append("$}%")
    return "\n".join(lineas)


def extraer_submatriz_32_en_grilla_64(
    ruta_imagen,
    carpeta_salida,
    fila_mosaico=0,
    col_mosaico=0,
):
    """
    Usa una grilla con salto de 64x64 píxeles y extrae directamente la submatriz
    testigo de 32x32 píxeles ubicada en la esquina superior izquierda del mosaico
    (fila_mosaico, col_mosaico), sin reprocesar la imagen completa.
    """
    os.makedirs(carpeta_salida, exist_ok=True)
    with Image.open(ruta_imagen) as img:
        if img.mode not in ('RGB', 'L'):
            img = img.convert('RGB')

        ancho, alto = img.size
        y0 = fila_mosaico * SALTO_GRILLA_CAP5
        x0 = col_mosaico * SALTO_GRILLA_CAP5

        if (
            x0 < 0
            or y0 < 0
            or x0 + SALTO_GRILLA_CAP5 > ancho
            or y0 + SALTO_GRILLA_CAP5 > alto
        ):
            raise ValueError(
                f"El mosaico seleccionado excede las dimensiones de la imagen ({ancho}x{alto})."
            )

        # 1. Contexto visual del mosaico 64x64
        recorte_mosaico = img.crop(
            (x0, y0, x0 + SALTO_GRILLA_CAP5, y0 + SALTO_GRILLA_CAP5)
        )
        ruta_mosaico_color = os.path.join(
            carpeta_salida, "mosaico_actual_ampliado.png"
        )
        _guardar_png_optimizado(
            recorte_mosaico.resize((256, 256), resample=_RESAMPLE_NEAREST),
            ruta_mosaico_color,
            max_lado=None,
        )

        # 2. Submatriz testigo de 32x32 (esquina superior izquierda del mosaico 64x64)
        recorte_32 = img.crop(
            (x0, y0, x0 + TAM_SUBMATRIZ_CAP5, y0 + TAM_SUBMATRIZ_CAP5)
        )
        recorte_32_gris = (
            recorte_32 if recorte_32.mode == 'L' else recorte_32.convert('L')
        )
        ruta_32_gris = os.path.join(
            carpeta_salida, "submatriz_32x32_gris_actual_ampliada.png"
        )
        _guardar_png_optimizado(
            recorte_32_gris.resize((256, 256), resample=_RESAMPLE_NEAREST),
            ruta_32_gris,
            max_lado=None,
        )

        matriz_32_gris = np.array(recorte_32_gris, dtype=float).tolist()

    print(f"-> Mosaico 64x64 (contexto) guardado en      : {ruta_mosaico_color}")
    print(f"-> Submatriz 32x32 (luminancia) guardada en  : {ruta_32_gris}")
    return matriz_32_gris, (x0, y0)


def ejecutar_flujo_32x32(
    matriz_32x32,
    familia='haar',
    niveles=NIVELES_CAP5,
    delta_base=None,
    pesos_detalle=None,
    peso_aprox=None,
    precondicionar_db2=True,
):
    """
    Ejecuta en memoria las 5 etapas completas sobre la submatriz testigo de 32x32
    en 3 niveles (32 -> 16 -> 8 -> 4) y devuelve todas las matrices y métricas.
    """
    delta_def, peso_aprox_def, pesos_det_def = PesosPorDefectoLuminancia()
    if delta_base is None:
        delta_base = delta_def
    if peso_aprox is None:
        peso_aprox = peso_aprox_def
    if pesos_detalle is None:
        pesos_detalle = pesos_det_def

    if familia == 'haar':
        parametros = filtros_haar()
    elif familia == 'db2':
        parametros = parametros_db2()
    else:
        raise ValueError("Familia debe ser 'haar' o 'db2'.")

    matriz_32_desplazada = (
        np.array(matriz_32x32, dtype=float) - 128.0
    ).tolist()

    # Nivel 1: cA_1 (16x16) y detalles W_1 = (cH_1, cV_1, cD_1) de 16x16
    coefs_1nivel = descomposicion_por_niveles_2d(
        matriz_32_desplazada,
        1,
        familia,
        parametros,
        precondicionar=precondicionar_db2,
    )
    matriz_cA1 = np.array(coefs_1nivel[0], dtype=float)

    # 3 niveles completos: [cA_3 (4x4), W_3 (4x4), W_2 (8x8), W_1 (16x16)]
    coefs_3niv = descomposicion_por_niveles_2d(
        matriz_32_desplazada,
        niveles,
        familia,
        parametros,
        precondicionar=precondicionar_db2,
    )
    matriz_cA1_descompuesta = ensamblar_matriz_coeficientes_2d(coefs_3niv[:-1])

    # Cuantización sobre los 1024 coeficientes de los 3 niveles
    coefs_cuant, lista_plana_q, _ = cuantizacion_ponderada(
        coefs_3niv, delta_base, pesos_detalle, peso_aprox
    )
    matriz_cA1_cuant = ensamblar_matriz_coeficientes_2d(coefs_cuant[:-1])

    total_coefs = len(lista_plana_q)  # 1024
    ceros_totales = sum(1 for v in lista_plana_q if v == 0)

    # Codificación RLE y Huffman
    bits_huff_dir, _, entropia_dir, long_media_dir = codificacion_huffman(
        lista_plana_q
    )
    pares_rle = codificacion_rle(lista_plana_q)
    bits_rle_huff, dicc_rle, entropia_rle, long_media_rle = codificacion_huffman(
        pares_rle
    )

    # Descuantización y reconstrucción inversa de 3 niveles (32x32)
    coefs_descuant = descuantizacion_ponderada(
        coefs_cuant, delta_base, pesos_detalle, peso_aprox
    )
    matriz_cA1_descuant = ensamblar_matriz_coeficientes_2d(coefs_descuant[:-1])

    rec_desp = reconstruccion_por_niveles_2d(
        coefs_descuant,
        niveles,
        familia,
        parametros,
        precondicionar=precondicionar_db2,
    )
    matriz_32_reconstruida = np.clip(
        np.round(np.array(rec_desp, dtype=float) + 128.0), 0, 255
    ).astype(int)

    cr_val = (total_coefs * 8) / len(bits_rle_huff)

    return {
        'familia': familia,
        'precondicionar_db2': precondicionar_db2,
        'matriz_32_orig': matriz_32x32,
        'matriz_32_desp': matriz_32_desplazada,
        'matriz_cA1': matriz_cA1,
        'matriz_cA1_descompuesta': matriz_cA1_descompuesta,
        'matriz_cA1_cuant': matriz_cA1_cuant,
        'matriz_cA1_descuant': matriz_cA1_descuant,
        'detalles_w1': coefs_3niv[-1],      # (cH_1, cV_1, cD_1) en float
        'detalles_w1_q': coefs_cuant[-1],   # (cH_1_q, cV_1_q, cD_1_q) en int
        'matriz_32_rec': matriz_32_reconstruida,
        'total_coefs': total_coefs,
        'ceros': ceros_totales,
        'porc_ceros': ceros_totales / float(total_coefs) * 100.0,
        'prob_cero': ceros_totales / float(total_coefs),
        'entropia_dir': entropia_dir,
        'long_media_dir': long_media_dir,
        'bits_dir': len(bits_huff_dir),
        'pares_rle': pares_rle,
        'num_pares_rle': len(pares_rle),
        'simbolos_rle': len(set(pares_rle)),
        'dicc_rle': dicc_rle,
        'entropia_rle': entropia_rle,
        'long_media_rle': long_media_rle,
        'bits': len(bits_rle_huff),
        'cr': cr_val,
    }


def seleccionar_detalle_nivel1_interactivo(res_haar, res_db2_pre):
    """
    Muestra explícitamente las 3 subbandas de detalle del 1er nivel (cH_1, cV_1, cD_1)
    junto con la cantidad de coeficientes no nulos que conservan tras cuantizar y su
    energía, y permite al usuario elegir cuál desea exportar para el Capítulo 5.
    """
    print("\n--- Selección de la matriz de detalle del 1er nivel (16x16) ---")
    print(
        "Elija cuál de las 3 subbandas de detalle de nivel 1 desea mostrar en el Capítulo 5:"
    )

    mejor_clave = '1'
    mejor_puntaje = (-1, -1.0)

    for clave, (idx_det, simbolo, nombre) in OPCIONES_DETALLE_NIVEL1.items():
        h_f = np.array(res_haar['detalles_w1'][idx_det], dtype=float)
        h_q = np.array(res_haar['detalles_w1_q'][idx_det], dtype=int)
        d_q = np.array(res_db2_pre['detalles_w1_q'][idx_det], dtype=int)

        nn_h_q = int(np.count_nonzero(h_q))
        nn_d_q = int(np.count_nonzero(d_q))
        nn_h_f = int(np.count_nonzero(np.abs(h_f) >= 0.005))
        energia_h = float(np.sum(h_f ** 2))

        puntaje = (nn_h_q + nn_d_q, energia_h)
        if puntaje > mejor_puntaje:
            mejor_puntaje = puntaje
            mejor_clave = clave

        print(
            f"  {clave}. {nombre.capitalize():<19} ({simbolo}) | "
            f"No nulos sin cuantizar (Haar): {nn_h_f:>3}/256 | "
            f"No nulos tras cuantizar -> Haar: {nn_h_q:>3}/256, DB2(CDV): {nn_d_q:>3}/256"
        )

    eleccion = input(
        f"Ingrese su opción (1, 2 o 3) [recomendado {mejor_clave}]: "
    ).strip()
    if eleccion not in OPCIONES_DETALLE_NIVEL1:
        if eleccion != '':
            print(
                f"Opción no válida ('{eleccion}'). Se utilizará la opción recomendada ({mejor_clave})."
            )
        eleccion = mejor_clave

    idx_det, simbolo, nombre = OPCIONES_DETALLE_NIVEL1[eleccion]
    print(f"-> Subbanda de detalle seleccionada: {nombre} ({simbolo}).")
    return idx_det, simbolo, nombre


def exportar_resultados_32x32_cap5(
    res,
    idx_detalle,
    carpeta_salida='salida_mosaico_tesis',
):
    """
    Guarda las imágenes reconstruidas del bloque 32x32 y exporta a auto_tex/
    todas las matrices LaTeX correspondientes (32x32 truncadas a 16x16 con
    puntos suspensivos, cA_1 de 16x16, niveles 2 y 3 recursivos sobre cA_1,
    la subbanda de detalle de nivel 1 elegida y la tabla RLE-Huffman).
    """
    os.makedirs(carpeta_salida, exist_ok=True)
    carpeta_auto = os.path.join(carpeta_salida, "auto_tex")
    os.makedirs(carpeta_auto, exist_ok=True)

    familia = res['familia']
    precond = res['precondicionar_db2']
    suf_pre = "_preCDV" if (familia == 'db2' and precond) else ""

    # Imagen reconstruida ampliada del bloque testigo de 32x32
    rec_u8 = res['matriz_32_rec'].astype(np.uint8)
    ruta_img_rec = os.path.join(
        carpeta_salida,
        f"reconstruida_32x32_{familia}_niv{NIVELES_CAP5}{suf_pre}_ampliada.png",
    )
    _guardar_png_optimizado(
        Image.fromarray(rec_u8, mode='L').resize(
            (256, 256), resample=_RESAMPLE_NEAREST
        ),
        ruta_img_rec,
        max_lado=None,
    )

    mat_det_float = res['detalles_w1'][idx_detalle]
    mat_det_cuant = res['detalles_w1_q'][idx_detalle]
    es_ent_desq = bool(
        np.all(
            np.abs(res['matriz_cA1_descuant'] - np.round(res['matriz_cA1_descuant']))
            < 1e-9
        )
    )

    if familia == 'haar':
        archivos_ind = {
            "mat_original_32x32.tex": matriz_32x32_truncada_a_latex(
                res['matriz_32_orig'], n_mostrar=16, es_entero=True
            ),
            "mat_centrada_32x32.tex": matriz_32x32_truncada_a_latex(
                res['matriz_32_desp'], n_mostrar=16, es_entero=True
            ),
            "mat_haar_1nivel.tex": matriz_16x16_subbandas_cap5(
                res['matriz_cA1'], niveles=0, es_entero=False
            ),
            "mat_haar_1nivel_detalle.tex": matriz_16x16_subbandas_cap5(
                mat_det_float, niveles=0, es_entero=False
            ),
            "mat_haar_1nivel_detalle_cuant.tex": matriz_16x16_subbandas_cap5(
                mat_det_cuant, niveles=0, es_entero=True
            ),
            "mat_haar_3niveles.tex": matriz_16x16_subbandas_cap5(
                res['matriz_cA1_descompuesta'], niveles=2, es_entero=False
            ),
            "mat_haar_3niv_cuant.tex": matriz_16x16_subbandas_cap5(
                res['matriz_cA1_cuant'], niveles=2, es_entero=True
            ),
            "mat_haar_3niv_descuant.tex": matriz_16x16_subbandas_cap5(
                res['matriz_cA1_descuant'], niveles=2, es_entero=es_ent_desq
            ),
            "mat_haar_3niv_rec.tex": matriz_32x32_truncada_a_latex(
                res['matriz_32_rec'], n_mostrar=16, es_entero=True
            ),
        }
        # Alias por compatibilidad con versiones anteriores de capitulo_5.tex
        archivos_ind["mat_original_16x16.tex"] = archivos_ind[
            "mat_original_32x32.tex"
        ]
        archivos_ind["mat_centrada_16x16.tex"] = archivos_ind[
            "mat_centrada_32x32.tex"
        ]

        for nombre_arch, contenido_tex in archivos_ind.items():
            with open(
                os.path.join(carpeta_auto, nombre_arch), 'w', encoding='utf-8'
            ) as fa:
                fa.write(contenido_tex + "\n")

        # Tabla resumida de Huffman sobre los pares RLE del bloque 32x32
        bs = chr(92)
        salto = " " + bs + bs
        conteo_rle = Counter(res['pares_rle'])
        total_pares = res['num_pares_rle']
        dicc_rle = res['dicc_rle']
        pares_ordenados = sorted(
            conteo_rle.items(), key=lambda x: (-x[1], x[0])
        )

        lineas_tab_rle = [
            bs + "begin{tabular}{cccc}",
            "\t" + bs + "hline",
            f"\tPar RLE $(v_k, l_k)$ & Frecuencia & Probabilidad $p_k$ & Código de Huffman $w_k${salto}",
            "\t" + bs + "hline",
        ]

        max_filas_mostrar = 10
        if len(pares_ordenados) <= max_filas_mostrar + 5:
            for par, frec in pares_ordenados:
                prob_p = frec / float(total_pares)
                cod_p = dicc_rle[par]
                lineas_tab_rle.append(
                    f"\t$({int(par[0])},\\,{int(par[1])})$ & ${frec}$ & ${prob_p:.4f}$ & {bs}texttt{{{cod_p}}}{salto}"
                )
        else:
            principales = pares_ordenados[:max_filas_mostrar]
            restantes = pares_ordenados[max_filas_mostrar:]

            # Busca la racha más larga de ceros (0, k) fuera del top 10 para mostrarla explícitamente
            rachas_cero_resto = [
                item for item in restantes if item[0][0] == 0
            ]
            par_racha_max = (
                max(rachas_cero_resto, key=lambda x: x[0][1])
                if rachas_cero_resto
                else None
            )

            for par, frec in principales:
                prob_p = frec / float(total_pares)
                cod_p = dicc_rle[par]
                lineas_tab_rle.append(
                    f"\t$({int(par[0])},\\,{int(par[1])})$ & ${frec}$ & ${prob_p:.4f}$ & {bs}texttt{{{cod_p}}}{salto}"
                )

            if par_racha_max is not None:
                restantes = [x for x in restantes if x != par_racha_max]
                lineas_tab_rle.append(
                    f"\t${bs}vdots$ & ${bs}vdots$ & ${bs}vdots$ & ${bs}vdots${salto}"
                )
                par_m, frec_m = par_racha_max
                prob_m = frec_m / float(total_pares)
                cod_m = dicc_rle[par_m]
                lineas_tab_rle.append(
                    f"\t$({int(par_m[0])},\\,{int(par_m[1])})$ & ${frec_m}$ & ${prob_m:.4f}$ & {bs}texttt{{{cod_m}}}{salto}"
                )

            if restantes:
                frec_resto = sum(f for _, f in restantes)
                prob_resto = frec_resto / float(total_pares)
                longs_resto = [len(dicc_rle[p]) for p, _ in restantes]
                l_min, l_max = min(longs_resto), max(longs_resto)
                rango_bits = (
                    f"{l_min} bits"
                    if l_min == l_max
                    else f"{l_min}--{l_max} bits"
                )
                lineas_tab_rle.append("\t" + bs + "hline")
                lineas_tab_rle.append(
                    f"\tOtros {len(restantes)} pares menos frecuentes & ${frec_resto}$ & ${prob_resto:.4f}$ & {rango_bits}{salto}"
                )

        lineas_tab_rle.append("\t" + bs + "hline")
        lineas_tab_rle.append(
            f"\t{bs}textbf{{Total ({len(pares_ordenados)} símbolos)}} & ${total_pares}$ & $1.0000$ & ---{salto}"
        )
        lineas_tab_rle.append("\t" + bs + "hline")
        lineas_tab_rle.append(bs + "end{tabular}%")

        with open(
            os.path.join(carpeta_auto, "tabla_huffman_rle.tex"),
            'w',
            encoding='utf-8',
        ) as ftr:
            ftr.write("\n".join(lineas_tab_rle) + "\n")

        nombre_fam = f"Haar (niveles={NIVELES_CAP5})"
    else:
        pref = "db2_pre" if precond else "db2_sin"
        archivos_ind = {
            f"mat_{pref}_1nivel.tex": matriz_16x16_subbandas_cap5(
                res['matriz_cA1'], niveles=0, es_entero=False
            ),
            f"mat_{pref}_1nivel_detalle.tex": matriz_16x16_subbandas_cap5(
                mat_det_float, niveles=0, es_entero=False
            ),
            f"mat_{pref}_1nivel_detalle_cuant.tex": matriz_16x16_subbandas_cap5(
                mat_det_cuant, niveles=0, es_entero=True
            ),
            f"mat_{pref}_3niv.tex": matriz_16x16_subbandas_cap5(
                res['matriz_cA1_descompuesta'], niveles=2, es_entero=False
            ),
            f"mat_{pref}_cuant.tex": matriz_16x16_subbandas_cap5(
                res['matriz_cA1_cuant'], niveles=2, es_entero=True
            ),
            f"mat_{pref}_descuant.tex": matriz_16x16_subbandas_cap5(
                res['matriz_cA1_descuant'], niveles=2, es_entero=es_ent_desq
            ),
            f"mat_{pref}_rec.tex": matriz_32x32_truncada_a_latex(
                res['matriz_32_rec'], n_mostrar=16, es_entero=True
            ),
        }
        archivos_ind[f"mat_{pref}_2niv.tex"] = archivos_ind[
            f"mat_{pref}_3niv.tex"
        ]

        for nombre_arch, contenido_tex in archivos_ind.items():
            with open(
                os.path.join(carpeta_auto, nombre_arch), 'w', encoding='utf-8'
            ) as fa:
                fa.write(contenido_tex + "\n")

        nombre_fam = (
            f"Daubechies 2 ({'con' if precond else 'sin'} precondicionamiento CDV, "
            f"niveles={NIVELES_CAP5})"
        )

    print(f"\n=== Resumen submatriz 32x32 (Cap. 5) - {nombre_fam} ===")
    print(
        f"Coeficientes anulados : {res['ceros']}/{res['total_coefs']} ({res['porc_ceros']:.2f}%)"
    )
    print(
        f"Pares RLE             : {res['num_pares_rle']} | Bits (RLE+Huffman): {res['bits']} bits | CR: {res['cr']:.4f}:1"
    )
    print(f"Imagen reconstruida   : {ruta_img_rec}")


def exportar_variables_cap5(
    carpeta_salida,
    fila_mos_1,
    col_mos_1,
    coords,
    matriz_32x32,
    res_haar3,
    res_db2_sin,
    res_db2_pre,
    simb_detalle,
    nombre_detalle,
):
    """
    Exporta a auto_tex/variables_mosaico.tex las macros numéricas y de
    coordenadas del análisis paso a paso del Capítulo 5 (submatriz 32x32 en 3 niveles).
    """
    carpeta_auto = os.path.join(carpeta_salida, "auto_tex")
    os.makedirs(carpeta_auto, exist_ok=True)
    bs = chr(92)

    media_mosaico = float(np.mean(np.array(matriz_32x32, dtype=float)))
    cota_sup_shannon = res_haar3['entropia_dir'] + 1.0
    cota_sup_shannon_rle = res_haar3['entropia_rle'] + 1.0

    lineas_vars = [
        "% Variables autogeneradas por analisis_mosaico_tesis.py (Cap. 5 - bloque 32x32 en 3 niveles)",
        f"{bs}renewcommand{{{bs}TamMosaico}}{{{SALTO_GRILLA_CAP5}}}",
        f"{bs}renewcommand{{{bs}FilaMosaico}}{{{fila_mos_1}}}",
        f"{bs}renewcommand{{{bs}ColMosaico}}{{{col_mos_1}}}",
        f"{bs}renewcommand{{{bs}CoordX}}{{{coords[0]}}}",
        f"{bs}renewcommand{{{bs}CoordY}}{{{coords[1]}}}",
        f"{bs}renewcommand{{{bs}MediaMosaico}}{{{media_mosaico:.1f}}}",
        f"{bs}renewcommand{{{bs}CerosHaarTres}}{{{res_haar3['ceros']}}}",
        f"{bs}renewcommand{{{bs}PorcCerosHaarTres}}{{{res_haar3['porc_ceros']:.2f}}}",
        f"{bs}renewcommand{{{bs}ProbCeroHaarTres}}{{{res_haar3['prob_cero']:.4f}}}",
        f"{bs}renewcommand{{{bs}EntropiaDirHaarTres}}{{{res_haar3['entropia_dir']:.4f}}}",
        f"{bs}renewcommand{{{bs}LongMediaDirHaarTres}}{{{res_haar3['long_media_dir']:.4f}}}",
        f"{bs}renewcommand{{{bs}CotaSupShannonHaarTres}}{{{cota_sup_shannon:.4f}}}",
        f"{bs}renewcommand{{{bs}BitsDirHaarTres}}{{{res_haar3['bits_dir']}}}",
        f"{bs}renewcommand{{{bs}ParesRLEHaarTres}}{{{res_haar3['num_pares_rle']}}}",
        f"{bs}renewcommand{{{bs}SimbolosRLEHaarTres}}{{{res_haar3['simbolos_rle']}}}",
        f"{bs}renewcommand{{{bs}EntropiaRLEHaarTres}}{{{res_haar3['entropia_rle']:.4f}}}",
        f"{bs}renewcommand{{{bs}LongMediaRLEHaarTres}}{{{res_haar3['long_media_rle']:.4f}}}",
        f"{bs}renewcommand{{{bs}CotaSupShannonRLEHaarTres}}{{{cota_sup_shannon_rle:.4f}}}",
        f"{bs}renewcommand{{{bs}BitsRLEHaarTres}}{{{res_haar3['bits']}}}",
        f"{bs}renewcommand{{{bs}CRHaarTres}}{{{res_haar3['cr']:.4f}}}",
        f"{bs}renewcommand{{{bs}CerosDbDosSin}}{{{res_db2_sin['ceros']}}}",
        f"{bs}renewcommand{{{bs}PorcCerosDbDosSin}}{{{res_db2_sin['porc_ceros']:.2f}}}",
        f"{bs}renewcommand{{{bs}CerosDbDosPre}}{{{res_db2_pre['ceros']}}}",
        f"{bs}renewcommand{{{bs}PorcCerosDbDosPre}}{{{res_db2_pre['porc_ceros']:.2f}}}",
        f"{bs}providecommand{{{bs}SubbandaDetalleUno}}{{cH_1}}",
        f"{bs}renewcommand{{{bs}SubbandaDetalleUno}}{{{simb_detalle}}}",
        f"{bs}providecommand{{{bs}NombreDetalleUno}}{{detalle horizontal}}",
        f"{bs}renewcommand{{{bs}NombreDetalleUno}}{{{nombre_detalle}}}",
    ]
    with open(
        os.path.join(carpeta_auto, "variables_mosaico.tex"),
        'w',
        encoding='utf-8',
    ) as fv:
        fv.write("\n".join(lineas_vars) + "\n")

    print(
        f"\n-> Matrices (32x32 truncadas y vistas 16x16 de cA_1 / {simb_detalle}), "
        f"tabla RLE-Huffman y variables actualizadas en: {carpeta_auto}"
    )


# =========================================================================
# EXPORTACIÓN DE MÉTRICAS GLOBALES PARA EL CAPÍTULO 6 (IMAGEN COMPLETA)
# =========================================================================

def _evaluar_familia_imagen_completa(
    canales_imagen,
    canales_trabajo,
    es_color,
    tam_mosaico,
    niveles_deseados,
    familia,
    deltas_canal,
    pesos_aprox_canal,
    pesos_detalle_canal,
):
    if familia == 'haar':
        parametros_wavelet = filtros_haar()
        L = len(parametros_wavelet[0])
    elif familia == 'db2':
        parametros_wavelet = parametros_db2()
        L = len(parametros_wavelet[0])
    else:
        raise ValueError("Familia no válida.")

    dimension_filas = len(canales_imagen[0])
    dimension_cols = len(canales_imagen[0][0])
    niveles_max = calcular_niveles_maximos(tam_mosaico, tam_mosaico, L)
    niveles_efectivos = min(niveles_deseados, niveles_max)

    canales_reconstruidos = []
    bits_comprimidos = 0
    bits_originales = (
        dimension_filas * dimension_cols * len(canales_trabajo) * 8
    )

    for c_idx, matriz_canal in enumerate(canales_trabajo):
        delta_base = deltas_canal[c_idx]
        peso_aprox = pesos_aprox_canal[c_idx]
        pesos_detalle = pesos_detalle_canal[c_idx]

        cadena_bits, dicc_huff, dim_subbandas_mos, _ = (
            comprimir_canal_por_mosaicos(
                matriz_canal,
                tam_mosaico,
                niveles_efectivos,
                familia,
                parametros_wavelet,
                delta_base,
                pesos_detalle,
                peso_aprox,
            )
        )
        bits_comprimidos += len(cadena_bits)

        matriz_rec = descomprimir_canal_por_mosaicos(
            cadena_bits,
            dicc_huff,
            dimension_filas,
            dimension_cols,
            tam_mosaico,
            niveles_efectivos,
            dim_subbandas_mos,
            familia,
            parametros_wavelet,
            delta_base,
            pesos_detalle,
            peso_aprox,
        )
        canales_reconstruidos.append(matriz_rec)

    if es_color:
        canales_finales = ycbcr_a_rgb(canales_reconstruidos)
    else:
        canales_finales = [
            (np.array(canales_reconstruidos[0], dtype=float) + 128.0).tolist()
        ]

    cr_val = bits_originales / bits_comprimidos
    mse_val, psnr_val, ssim_val = calcular_metricas(
        canales_imagen, canales_finales
    )

    return {
        'niveles': niveles_efectivos,
        'cr': cr_val,
        'mse': mse_val,
        'psnr': psnr_val,
        'ssim': ssim_val,
    }


def guardar_datos_globales_haar_y_db2(
    ruta_imagen,
    tam_mosaico=64,
    niveles_deseados=3,
    deltas_canal=None,
    pesos_aprox_canal=None,
    pesos_detalle_canal=None,
    resultado_previo=None,
    guardar_archivo=True,
):
    """
    Exportación exclusiva para el Capítulo 6 sobre la imagen completa: evalúa
    Wavelet de Haar y Daubechies 2 (DB2), muestra en consola CR, ECM, PSNR y SSIM
    y, si guardar_archivo=True, guarda '<nombre_de_la_imagen>_datos.txt'.
    """
    canales_imagen, es_color = cargar_imagen_para_mosaicos(
        ruta_imagen, tam_mosaico
    )

    if (
        deltas_canal is None
        or pesos_aprox_canal is None
        or pesos_detalle_canal is None
    ):
        deltas_canal, pesos_aprox_canal, pesos_detalle_canal = (
            configurar_parametros_cuantizacion(es_color)
        )

    if es_color:
        canales_trabajo = rgb_a_ycbcr(canales_imagen)
    else:
        canales_trabajo = [
            (np.array(canales_imagen[0], dtype=float) - 128.0).tolist()
        ]

    print(
        "\nCalculando resultados globales comparativos sobre imagen completa (Haar y DB2)..."
    )

    if resultado_previo is not None and resultado_previo.get('familia') == 'haar':
        res_haar = resultado_previo
    else:
        res_haar = _evaluar_familia_imagen_completa(
            canales_imagen,
            canales_trabajo,
            es_color,
            tam_mosaico,
            niveles_deseados,
            'haar',
            deltas_canal,
            pesos_aprox_canal,
            pesos_detalle_canal,
        )

    if resultado_previo is not None and resultado_previo.get('familia') == 'db2':
        res_db2 = resultado_previo
    else:
        res_db2 = _evaluar_familia_imagen_completa(
            canales_imagen,
            canales_trabajo,
            es_color,
            tam_mosaico,
            niveles_deseados,
            'db2',
            deltas_canal,
            pesos_aprox_canal,
            pesos_detalle_canal,
        )

    lineas = [
        f"Imagen completa: {os.path.basename(ruta_imagen)} | Mosaico: {tam_mosaico}x{tam_mosaico}",
        "--- Resultados Globales Capítulo 6 (Wavelet de Haar y DB2) ---",
        "",
        f"[Wavelet de Haar (niveles = {res_haar['niveles']})]",
        f"Relación de compresión total (CR): {res_haar['cr']:.4f}:1",
        f"Error Cuadrático Medio (MSE / ECM): {res_haar['mse']:.4f}",
        f"Relación Señal-Ruido Pico (PSNR): {res_haar['psnr']:.2f} dB",
        f"Índice de Similitud Estructural (SSIM): {res_haar['ssim']:.4f}",
        "",
        f"[Wavelet de Daubechies 2 - DB2 (niveles = {res_db2['niveles']})]",
        f"Relación de compresión total (CR): {res_db2['cr']:.4f}:1",
        f"Error Cuadrático Medio (MSE / ECM): {res_db2['mse']:.4f}",
        f"Relación Señal-Ruido Pico (PSNR): {res_db2['psnr']:.2f} dB",
        f"Índice de Similitud Estructural (SSIM): {res_db2['ssim']:.4f}",
    ]
    contenido = "\n".join(lineas) + "\n"
    print("\n" + contenido)

    if guardar_archivo:
        directorio_img = os.path.dirname(os.path.abspath(ruta_imagen))
        nombre_base = os.path.splitext(os.path.basename(ruta_imagen))[0]
        ruta_archivo_datos = os.path.join(
            directorio_img, f"{nombre_base}_datos.txt"
        )
        with open(ruta_archivo_datos, 'w', encoding='utf-8') as f_out:
            f_out.write(contenido)
        print(f"-> Archivo de datos guardado exitosamente en: {ruta_archivo_datos}")
        return ruta_archivo_datos

    return None


def main_interactivo(
    ruta_imagen=None,
    tam_mosaico=None,
    niveles_deseados=3,
    delta_base=None,
    pesos_detalle=None,
    peso_aprox=None,
    deltas_canal=None,
    pesos_aprox_canal=None,
    pesos_detalle_canal=None,
    resultado_previo=None,
    modo_preseleccionado=None,
):
    """
    Función de entrada invocada desde main.py o de manera directa.
      - Opción 1 (modo_preseleccionado='1'): Capítulo 5. Trabaja directamente sobre una
        submatriz de 32x32 (en 3 niveles) ubicada en la grilla de salto 64x64, sin pedir
        tamaño de mosaico y ofreciendo las 3 opciones de subbandas de detalle de nivel 1.
      - Opción 2 (modo_preseleccionado='2'): Capítulo 6. Exporta métricas globales sobre
        la imagen completa.
      - Opción 3: Guarda canales YCbCr (color y escala de grises).
      - Opción 4: Guarda niveles de descomposición 1, 2 y 3 (mosaico 64x64).
      - Opción 5: Sale del programa sin realizar ninguna acción.
    """
    ruta_def = ruta_imagen if ruta_imagen else os.path.join('imagenes', 'foto_prueba.png')
    carpeta_def = 'salida_mosaico_tesis'

    if modo_preseleccionado is not None:
        modo_accion = str(modo_preseleccionado).strip()
    else:
        print("\n==================================================================")
        print("  ANÁLISIS PARA LA TESIS (CAPÍTULOS 5 Y 6)")
        print("==================================================================")
        print("Seleccione la acción que desea realizar:")
        print(
            "  1. Generar matrices paso a paso sobre submatriz 32x32 en 3 niveles (Capítulo 5)"
        )
        print(
            "  2. Exportar métricas globales sobre la imagen completa Haar vs. DB2 (Capítulo 6)"
        )
        print(
            "  3. Guardar canales YCbCr (en color y en escala de grises)"
        )
        print(
            "  4. Guardar niveles de descomposición 1, 2 y 3 de la imagen (mosaico 64x64)"
        )
        print("  5. Salir")
        modo_accion = input(
            "Ingrese su opción (1-5) [por defecto 1]: "
        ).strip()

    if modo_accion == '5':
        print("Saliendo del programa.")
        return

    if modo_accion not in ('', '1', '2', '3', '4'):
        print(f"Opción no válida ('{modo_accion}'). Saliendo del programa.")
        return

    if ruta_imagen is None:
        ruta_imagen = (
            input(f"Ruta de la imagen de entrada [{ruta_def}]: ").strip()
            or ruta_def
        )

    # --- MODO 2: Capítulo 6 ---
    if modo_accion == '2':
        if tam_mosaico is None:
            tam_str = input(
                "Tamaño del mosaico T = 2^P [por defecto 64]: "
            ).strip()
            tam_mosaico = int(tam_str) if tam_str else 64
        guardar_str = (
            input(
                "¿Desea guardar también las métricas en <imagen>_datos.txt? (s/n) [por defecto s]: "
            )
            .strip()
            .lower()
        )
        guardar_txt = guardar_str != 'n'
        guardar_datos_globales_haar_y_db2(
            ruta_imagen=ruta_imagen,
            tam_mosaico=tam_mosaico,
            niveles_deseados=niveles_deseados,
            deltas_canal=deltas_canal,
            pesos_aprox_canal=pesos_aprox_canal,
            pesos_detalle_canal=pesos_detalle_canal,
            resultado_previo=resultado_previo,
            guardar_archivo=guardar_txt,
        )
        return

    carpeta_salida = (
        input(
            f"Carpeta donde guardar imágenes y matrices [{carpeta_def}]: "
        ).strip()
        or carpeta_def
    )

    # --- MODO 3: Canales YCbCr ---
    if modo_accion == '3':
        guardar_canales_ycbcr_tesis(ruta_imagen, carpeta_salida)
        return

    # --- MODO 4: Niveles 1, 2 y 3 de la imagen completa (mosaico 64x64) ---
    if modo_accion == '4':
        guardar_niveles_descomposicion_imagen(
            ruta_imagen, carpeta_salida, tam_mosaico=64
        )
        return

    # --- MODO 1: Capítulo 5 (asume directamente matriz 32x32 con grilla de salto 64x64) ---
    if delta_base is None or pesos_detalle is None or peso_aprox is None:
        deltas_c, pesos_aprox_c, pesos_det_c = (
            configurar_parametros_cuantizacion(es_color=False)
        )
        delta_base = deltas_c[0]
        peso_aprox = pesos_aprox_c[0]
        pesos_detalle = pesos_det_c[0]

    try:
        with Image.open(ruta_imagen) as img_info:
            ancho_img, alto_img = img_info.size
    except Exception as e:
        print(f"Error al abrir la imagen para consultar dimensiones: {e}")
        return

    total_filas_mos = alto_img // SALTO_GRILLA_CAP5
    total_cols_mos = ancho_img // SALTO_GRILLA_CAP5

    print(
        f"\n-> La imagen ({alto_img}x{ancho_img} píxeles) tiene una grilla de "
        f"{total_filas_mos} filas x {total_cols_mos} columnas con salto de "
        f"{SALTO_GRILLA_CAP5}x{SALTO_GRILLA_CAP5} píxeles."
    )
    print(
        f"   Se tomará automáticamente la submatriz testigo de {TAM_SUBMATRIZ_CAP5}x{TAM_SUBMATRIZ_CAP5} "
        f"de la esquina superior izquierda del mosaico elegido (3 niveles en Haar y DB2)."
    )

    fila_mos_def_1 = min(5, total_filas_mos)
    col_mos_def_1 = min(5, total_cols_mos)

    f_mos_str = input(
        f"Elija la fila del mosaico (del 1 al {total_filas_mos}) [por defecto {fila_mos_def_1}]: "
    ).strip()
    fila_mos_1 = int(f_mos_str) if f_mos_str else fila_mos_def_1
    if not (1 <= fila_mos_1 <= total_filas_mos):
        print(f"Error: La fila debe estar entre 1 y {total_filas_mos}.")
        return
    fila_mosaico = fila_mos_1 - 1

    c_mos_str = input(
        f"Elija la columna del mosaico (del 1 al {total_cols_mos}) [por defecto {col_mos_def_1}]: "
    ).strip()
    col_mos_1 = int(c_mos_str) if c_mos_str else col_mos_def_1
    if not (1 <= col_mos_1 <= total_cols_mos):
        print(f"Error: La columna debe estar entre 1 y {total_cols_mos}.")
        return
    col_mosaico = col_mos_1 - 1

    try:
        matriz_32_gris, coords = extraer_submatriz_32_en_grilla_64(
            ruta_imagen=ruta_imagen,
            carpeta_salida=carpeta_salida,
            fila_mosaico=fila_mosaico,
            col_mosaico=col_mosaico,
        )
    except Exception as e:
        print(f"Error al extraer el mosaico: {e}")
        return

    print(
        f"\nCalculando descomposición en {NIVELES_CAP5} niveles sobre la submatriz "
        f"{TAM_SUBMATRIZ_CAP5}x{TAM_SUBMATRIZ_CAP5} del mosaico [{fila_mos_1}, {col_mos_1}] "
        f"(coordenadas x={coords[0]}, y={coords[1]})..."
    )

    res_haar3 = ejecutar_flujo_32x32(
        matriz_32_gris,
        familia='haar',
        niveles=NIVELES_CAP5,
        delta_base=delta_base,
        pesos_detalle=pesos_detalle,
        peso_aprox=peso_aprox,
        precondicionar_db2=False,
    )
    res_db2_pre = ejecutar_flujo_32x32(
        matriz_32_gris,
        familia='db2',
        niveles=NIVELES_CAP5,
        delta_base=delta_base,
        pesos_detalle=pesos_detalle,
        peso_aprox=peso_aprox,
        precondicionar_db2=True,
    )
    res_db2_sin = ejecutar_flujo_32x32(
        matriz_32_gris,
        familia='db2',
        niveles=NIVELES_CAP5,
        delta_base=delta_base,
        pesos_detalle=pesos_detalle,
        peso_aprox=peso_aprox,
        precondicionar_db2=False,
    )

    # Selección explícita de cuál de las 3 subbandas de detalle de nivel 1 exportar
    idx_detalle, simb_detalle, nombre_detalle = (
        seleccionar_detalle_nivel1_interactivo(res_haar3, res_db2_pre)
    )

    exportar_resultados_32x32_cap5(res_haar3, idx_detalle, carpeta_salida)
    exportar_resultados_32x32_cap5(res_db2_pre, idx_detalle, carpeta_salida)
    exportar_resultados_32x32_cap5(res_db2_sin, idx_detalle, carpeta_salida)

    exportar_variables_cap5(
        carpeta_salida=carpeta_salida,
        fila_mos_1=fila_mos_1,
        col_mos_1=col_mos_1,
        coords=coords,
        matriz_32x32=matriz_32_gris,
        res_haar3=res_haar3,
        res_db2_sin=res_db2_sin,
        res_db2_pre=res_db2_pre,
        simb_detalle=simb_detalle,
        nombre_detalle=nombre_detalle,
    )


if __name__ == '__main__':
    main_interactivo()