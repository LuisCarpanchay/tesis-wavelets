import os
import numpy as np

from imagen_espacio_color import (
    cargar_imagen_para_mosaicos,
    guardar_matriz_como_imagen,
    rgb_a_ycbcr,
    ycbcr_a_rgb,
)
from wavelet_haar import filtros_haar
from wavelet_db2 import parametros_db2
from transformada_2d import calcular_niveles_maximos
from cuantizacion import configurar_parametros_cuantizacion
from procesamiento_mosaicos import (
    comprimir_canal_por_mosaicos,
    descomprimir_canal_por_mosaicos,
    calcular_metricas,
)
from analisis_mosaico_tesis import (
    main_interactivo,
    guardar_datos_globales_haar_y_db2,
    guardar_canales_ycbcr_tesis,
    guardar_niveles_descomposicion_imagen,
)


def ejecutar_compresion_imagen(familia):
    ruta_def = os.path.join('imagenes', 'foto_prueba.png')
    ruta_imagen = (
        input(f"Ruta de la imagen de entrada [{ruta_def}]: ").strip() or ruta_def
    )

    tam_str = input("Tamaño del mosaico T = 2^P [por defecto 64]: ").strip()
    tam_mosaico = int(tam_str) if tam_str else 64

    niv_str = input("Niveles de descomposición j_0 [por defecto 3]: ").strip()
    niveles_deseados = int(niv_str) if niv_str else 3

    canales_imagen, es_color = cargar_imagen_para_mosaicos(
        ruta_imagen, tam_mosaico
    )
    deltas_canal, pesos_aprox_canal, pesos_detalle_canal = (
        configurar_parametros_cuantizacion(es_color)
    )

    if es_color:
        canales_trabajo = rgb_a_ycbcr(canales_imagen)
    else:
        canales_trabajo = [
            (np.array(canales_imagen[0], dtype=float) - 128.0).tolist()
        ]

    if familia == 'haar':
        parametros_wavelet = filtros_haar()
        L = len(parametros_wavelet[0])
        nombre_fam = "Wavelet de Haar"
    else:
        parametros_wavelet = parametros_db2()
        L = len(parametros_wavelet[0])
        nombre_fam = "Wavelet de Daubechies 2 (DB2)"

    dimension_filas = len(canales_imagen[0])
    dimension_cols = len(canales_imagen[0][0])
    niveles_max = calcular_niveles_maximos(tam_mosaico, tam_mosaico, L)
    niveles_efectivos = min(niveles_deseados, niveles_max)

    print(
        f"\nProcesando imagen con {nombre_fam} "
        f"(mosaicos {tam_mosaico}x{tam_mosaico}, niveles={niveles_efectivos})..."
    )

    canales_reconstruidos = []
    bits_comprimidos = 0
    bits_originales = (
        dimension_filas * dimension_cols * len(canales_trabajo) * 8
    )

    for c_idx, matriz_canal in enumerate(canales_trabajo):
        cadena_bits, dicc_huff, dim_subbandas_mos, _ = (
            comprimir_canal_por_mosaicos(
                matriz_canal,
                tam_mosaico,
                niveles_efectivos,
                familia,
                parametros_wavelet,
                deltas_canal[c_idx],
                pesos_detalle_canal[c_idx],
                pesos_aprox_canal[c_idx],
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
            deltas_canal[c_idx],
            pesos_detalle_canal[c_idx],
            pesos_aprox_canal[c_idx],
        )
        canales_reconstruidos.append(matriz_rec)

    if es_color:
        canales_finales = ycbcr_a_rgb(canales_reconstruidos)
    else:
        canales_finales = [
            (np.array(canales_reconstruidos[0], dtype=float) + 128.0).tolist()
        ]

    directorio_img = os.path.dirname(os.path.abspath(ruta_imagen))
    ruta_salida = os.path.join(
        directorio_img, f"imagen_reconstruida_{familia}.png"
    )
    guardar_matriz_como_imagen(canales_finales, ruta_salida, es_color)

    cr_val = bits_originales / bits_comprimidos
    mse_val, psnr_val, ssim_val = calcular_metricas(
        canales_imagen, canales_finales
    )

    print(f"\n--- Resultados ({nombre_fam}) ---")
    print(f"Relación de compresión (CR)        : {cr_val:.4f}:1")
    print(f"Error Cuadrático Medio (MSE / ECM) : {mse_val:.4f}")
    print(f"Relación Señal-Ruido Pico (PSNR)   : {psnr_val:.2f} dB")
    print(f"Índice de Similitud (SSIM)         : {ssim_val:.4f}")


def main():
    ruta_def = os.path.join('imagenes', 'foto_prueba.png')
    carpeta_def = 'salida_mosaico_tesis'

    while True:
        print("\n==================================================================")
        print("  COMPRESIÓN DE IMÁGENES MEDIANTE WAVELETS (HAAR Y DAUBECHIES 2)")
        print("==================================================================")
        print("  1. Comprimir y reconstruir imagen con Wavelet de Haar")
        print("  2. Comprimir y reconstruir imagen con Wavelet de Daubechies 2 (DB2)")
        print("  3. Generar matrices paso a paso sobre submatriz 32x32 (Capítulo 5)")
        print("  4. Calcular y mostrar únicamente las métricas globales Haar vs. DB2")
        print("  5. Guardar descomposición de canales YCbCr (en color y grises)")
        print("  6. Guardar niveles de descomposición de la imagen (niveles 1, 2 y 3, mosaico 64x64)")
        print("  7. Salir")

        opcion = input("\nSeleccione una opción (1-7): ").strip()

        if opcion == '1':
            ejecutar_compresion_imagen('haar')
        elif opcion == '2':
            ejecutar_compresion_imagen('db2')
        elif opcion == '3':
            main_interactivo(modo_preseleccionado='1')
        elif opcion == '4':
            ruta_imagen = (
                input(f"Ruta de la imagen de entrada [{ruta_def}]: ").strip()
                or ruta_def
            )
            tam_str = input(
                "Tamaño del mosaico T = 2^P [por defecto 64]: "
            ).strip()
            tam_mosaico = int(tam_str) if tam_str else 64
            niv_str = input(
                "Niveles de descomposición j_0 [por defecto 3]: "
            ).strip()
            niveles_deseados = int(niv_str) if niv_str else 3
            guardar_str = (
                input(
                    "¿Desea guardar también el archivo <imagen>_datos.txt? (s/n) [por defecto n]: "
                )
                .strip()
                .lower()
            )
            guardar_datos_globales_haar_y_db2(
                ruta_imagen=ruta_imagen,
                tam_mosaico=tam_mosaico,
                niveles_deseados=niveles_deseados,
                guardar_archivo=(guardar_str == 's'),
            )
        elif opcion == '5':
            ruta_imagen = (
                input(f"Ruta de la imagen de entrada [{ruta_def}]: ").strip()
                or ruta_def
            )
            carpeta_salida = (
                input(f"Carpeta de salida [{carpeta_def}]: ").strip()
                or carpeta_def
            )
            guardar_canales_ycbcr_tesis(ruta_imagen, carpeta_salida)
        elif opcion == '6':
            ruta_imagen = (
                input(f"Ruta de la imagen de entrada [{ruta_def}]: ").strip()
                or ruta_def
            )
            carpeta_salida = (
                input(f"Carpeta de salida [{carpeta_def}]: ").strip()
                or carpeta_def
            )
            guardar_niveles_descomposicion_imagen(
                ruta_imagen, carpeta_salida, tam_mosaico=64
            )
        elif opcion == '7':
            print("Programa finalizado.")
            break
        else:
            print("Opción no válida. Ingrese un número del 1 al 7.")


if __name__ == '__main__':
    main()