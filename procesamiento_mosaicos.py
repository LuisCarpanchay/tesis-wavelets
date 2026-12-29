import math
import numpy as np
from transformada_2d import descomposicion_por_niveles_2d, reconstruccion_por_niveles_2d
from cuantizacion import (
    cuantizacion_ponderada,
    descuantizacion_ponderada,
    reconstruir_estructura_coefs,
)
from codificacion_entropica import (
    codificacion_rle,
    decodificacion_rle,
    codificacion_huffman,
    decodificacion_huffman,
)


def comprimir_canal_por_mosaicos(
    matriz_canal,
    tam_mosaico,
    niveles,
    familia,
    parametros_wavelet,
    delta_base,
    pesos_detalle,
    peso_aprox=1.0,
):
    """
    Fundamento en la tesis: Sección 5.1 (fases 1 a 4, pág. 85) y Sección 5.7.4 (pág. 100).
    Divide el canal en mosaicos disjuntos de tamaño tam_mosaico x tam_mosaico, aplica
    la FWT-2D según la familia seleccionada ('haar' o 'db2'), cuantiza ponderadamente
    por subbanda y codifica la secuencia total del canal con RLE + Huffman.
    """
    filas = len(matriz_canal)
    cols = len(matriz_canal[0])

    lista_plana_canal = []
    dim_subbandas_mosaico = None
    total_mosaicos = 0

    for i in range(0, filas, tam_mosaico):
        for j in range(0, cols, tam_mosaico):
            mosaico = [
                fila[j : j + tam_mosaico]
                for fila in matriz_canal[i : i + tam_mosaico]
            ]

            # 1. Transformada Wavelet 2D sobre el mosaico según la familia elegida
            coefs_mosaico = descomposicion_por_niveles_2d(
                mosaico, niveles, familia, parametros_wavelet
            )

            # 2. Cuantización vectorial ponderada del mosaico
            _, lista_plana_mos, dim_subbandas = cuantizacion_ponderada(
                coefs_mosaico, delta_base, pesos_detalle, peso_aprox
            )

            if dim_subbandas_mosaico is None:
                dim_subbandas_mosaico = dim_subbandas

            lista_plana_canal.extend(lista_plana_mos)
            total_mosaicos += 1

    # 3. Codificación RLE + Huffman sobre la secuencia acumulada del canal
    pares_rle = codificacion_rle(lista_plana_canal)
    cadena_bits, dicc_huff, entropia, long_media = codificacion_huffman(pares_rle)

    info_codificacion = {
        'num_elementos_planos': len(lista_plana_canal),
        'num_pares_rle': len(pares_rle),
        'entropia': entropia,
        'longitud_media': long_media,
        'total_mosaicos': total_mosaicos,
    }

    return (
        cadena_bits,
        dicc_huff,
        dim_subbandas_mosaico,
        info_codificacion,
    )


def descomprimir_canal_por_mosaicos(
    cadena_bits,
    dicc_huff,
    filas,
    cols,
    tam_mosaico,
    niveles,
    dim_subbandas_mosaico,
    familia,
    parametros_wavelet,
    delta_base,
    pesos_detalle,
    peso_aprox=1.0,
):
    """
    Fundamento en la tesis: Sección 5.1 (fase 5, págs. 85-86) y Sección 5.5 (págs. 93-95).
    Decodifica el flujo binario (Huffman -> RLE), separa cada mosaico, descuantiza
    y aplica la FWT-2D inversa correspondiente a la familia seleccionada.
    """
    pares_decodificados = decodificacion_huffman(cadena_bits, dicc_huff)
    lista_plana_canal = decodificacion_rle(pares_decodificados)

    elem_por_mosaico = tam_mosaico * tam_mosaico
    matriz_canal_rec = [[0.0] * cols for _ in range(filas)]
    cursor = 0

    for i in range(0, filas, tam_mosaico):
        for j in range(0, cols, tam_mosaico):
            segmento_mosaico = lista_plana_canal[cursor : cursor + elem_por_mosaico]
            cursor += elem_por_mosaico

            coefs_cuant_mos = reconstruir_estructura_coefs(
                segmento_mosaico, dim_subbandas_mosaico
            )
            coefs_descuant_mos = descuantizacion_ponderada(
                coefs_cuant_mos, delta_base, pesos_detalle, peso_aprox
            )
            mosaico_rec = reconstruccion_por_niveles_2d(
                coefs_descuant_mos, niveles, familia, parametros_wavelet
            )

            for f_local in range(tam_mosaico):
                matriz_canal_rec[i + f_local][j : j + tam_mosaico] = mosaico_rec[
                    f_local
                ]

    return matriz_canal_rec


def calcular_ssim_canal_2d(
    matriz_orig, matriz_rec, tam_ventana=8, K1=0.01, K2=0.03, L=255.0
):
    """
    Fundamento: Sección 8.1.4 de tesis.pdf (pág. 226) y Sección 5.6 de main.pdf.
    Calcula el Índice de Similitud Estructural (SSIM) evaluando luminancia (medias
    locales mu_x, mu_y), contraste (varianzas sigma_x^2, sigma_y^2) y estructura
    (covarianza cruzada sigma_xy), con constantes de estabilidad C1 = (K1*L)^2 y
    C2 = (K2*L)^2 para rango dinámico L = 255.
    """
    x = np.clip(np.round(np.array(matriz_orig, dtype=float)), 0, 255)
    y = np.clip(np.round(np.array(matriz_rec, dtype=float)), 0, 255)

    C1 = (K1 * L) ** 2
    C2 = (K2 * L) ** 2

    filas, cols = x.shape

    def ssim_bloque(bx, by):
        mu_x = float(np.mean(bx))
        mu_y = float(np.mean(by))
        sigma_x2 = float(np.mean((bx - mu_x) ** 2))
        sigma_y2 = float(np.mean((by - mu_y) ** 2))
        sigma_xy = float(np.mean((bx - mu_x) * (by - mu_y)))

        numerador = (2.0 * mu_x * mu_y + C1) * (2.0 * sigma_xy + C2)
        denominador = (mu_x**2 + mu_y**2 + C1) * (sigma_x2 + sigma_y2 + C2)
        return numerador / denominador

    if filas <= 16 and cols <= 16:
        return ssim_bloque(x, y)

    valores_ssim = []
    for i in range(0, filas, tam_ventana):
        for j in range(0, cols, tam_ventana):
            bx = x[i : i + tam_ventana, j : j + tam_ventana]
            by = y[i : i + tam_ventana, j : j + tam_ventana]
            if bx.size > 0:
                valores_ssim.append(ssim_bloque(bx, by))
    return float(np.mean(valores_ssim))


def calcular_metricas(canales_originales, canales_reconstruidos):
    """
    Fundamento en la tesis: Sección 4.2.1, Ecuación (4.6) (pág. 76) y
    Sección 5.6, Ecuaciones (5.15)-(5.17) (págs. 95-96).
    Calcula el Error Cuadrático Medio (ECM / MSE), la Relación Señal-Ruido Pico (PSNR)
    y el Índice de Similitud Estructural (SSIM).
    """
    orig = np.clip(np.round(np.array(canales_originales, dtype=float)), 0, 255)
    rec = np.clip(np.round(np.array(canales_reconstruidos, dtype=float)), 0, 255)
    mse = float(np.mean((orig - rec) ** 2))
    if mse == 0.0:
        psnr = float('inf')
    else:
        psnr = 10.0 * math.log10((255.0**2) / mse)

    ssim_canales = [
        calcular_ssim_canal_2d(canales_originales[c], canales_reconstruidos[c])
        for c in range(len(canales_originales))
    ]
    ssim = float(np.mean(ssim_canales))
    return mse, psnr, ssim
