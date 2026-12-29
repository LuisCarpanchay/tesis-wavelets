import numpy as np


def PesosPorDefectoLuminancia():
    """
    Decisión de implementación:
    Define los parámetros por defecto para el canal de luminancia (Y) o escala de grises,
    de modo que los pasos efectivos w_n * Delta_base reproduzcan el esquema por subbandas:
      - Delta_base = 8.0
      - Aproximación (V_3): peso_aprox = 2.0 -> Paso = 16.0
      - Detalles Nivel 3 (W_3): pesos = (2.0, 2.0, 2.0) -> Pasos = (16.0, 16.0, 16.0)
      - Detalles Nivel 2 (W_2): pesos = (1.0, 1.0, 2.0) -> Pasos = (8.0, 8.0, 16.0)
      - Detalles Nivel 1 (W_1): pesos = (3.25, 4.0, 4.0) -> Pasos = (26.0, 32.0, 32.0)
    """
    delta_base = 8.0
    peso_aprox = 2.0
    pesos_detalle = [(2.0, 2.0, 2.0), (1.0, 1.0, 2.0), (3.25, 4.0, 4.0)]
    return delta_base, peso_aprox, pesos_detalle


def PesosPorDefectoCrominancia():
    """
    Decisión de implementación:
    Define los parámetros por defecto para los canales de crominancia (Cb, Cr):
      - Delta_base = 16.0
      - Aproximación (V_3): peso_aprox = 1.0 -> Paso = 16.0
      - Detalles Nivel 3 (W_3): pesos = (1.0, 1.0, 1.0) -> Pasos = (16.0, 16.0, 16.0)
      - Detalles Nivel 2 (W_2): pesos = (2.0, 2.0, 2.0) -> Pasos = (32.0, 32.0, 32.0)
      - Detalles Nivel 1 (W_1): pesos = (4.0, 4.0, 4.0) -> Pasos = (64.0, 64.0, 64.0)
    """
    delta_base = 16.0
    peso_aprox = 1.0
    pesos_detalle = [(1.0, 1.0, 1.0), (2.0, 2.0, 2.0), (4.0, 4.0, 4.0)]
    return delta_base, peso_aprox, pesos_detalle


def _obtener_pesos_subbanda(peso_nivel):
    if isinstance(peso_nivel, (tuple, list, np.ndarray)):
        return float(peso_nivel[0]), float(peso_nivel[1]), float(peso_nivel[2])
    peso_escalar = float(peso_nivel)
    return peso_escalar, peso_escalar, peso_escalar


def _parsear_lista_pesos(cadena):
    if ';' in cadena:
        niveles = cadena.split(';')
        pesos = []
        for niv in niveles:
            limpio = niv.replace('(', '').replace(')', '').strip()
            if not limpio:
                continue
            vals = [float(x.strip()) for x in limpio.split(',') if x.strip()]
            if len(vals) == 1:
                pesos.append(vals[0])
            elif len(vals) == 3:
                pesos.append((vals[0], vals[1], vals[2]))
            else:
                raise ValueError(
                    "Cada nivel debe especificar 1 peso escalar o 3 pesos (cH, cV, cD)."
                )
        return pesos
    return [float(x.strip()) for x in cadena.split(',') if x.strip()]


def configurar_parametros_cuantizacion(es_color):
    delta_y_def, peso_aprox_y_def, pesos_det_y_def = PesosPorDefectoLuminancia()
    delta_c_def, peso_aprox_c_def, pesos_det_c_def = PesosPorDefectoCrominancia()

    print("\n--- Configuración de Cuantización Ponderada por Subbandas ---")
    print("Presione Enter para utilizar los valores por defecto:")
    print(
        f"  Luminancia Y/Grises : Delta_base={delta_y_def}, "
        f"peso_aprox={peso_aprox_y_def}, pesos_detalle={pesos_det_y_def}"
    )
    if es_color:
        print(
            f"  Crominancia Cb, Cr  : Delta_base={delta_c_def}, "
            f"peso_aprox={peso_aprox_c_def}, pesos_detalle={pesos_det_c_def}"
        )

    personalizar = (
        input(
            "¿Desea ingresar manualmente otros pesos de cuantización? (s/n) [por defecto n]: "
        )
        .strip()
        .lower()
    )

    if personalizar == 's':
        print(
            "\nFormatos admitidos para pesos_detalle (de escala más gruesa W_j0 a más fina W_1):"
        )
        print(
            "  - Ternas (cH,cV,cD) por nivel separadas por ';': 2,2,2; 1,1,2; 3.25,4,4"
        )
        print("  - Un peso escalar por nivel separado por ',': 1.0, 2.0, 4.0")

        d_y_str = input(
            f"Delta_base para Luminancia Y / Grises [{delta_y_def}]: "
        ).strip()
        delta_y = float(d_y_str) if d_y_str else delta_y_def

        pa_y_str = input(
            f"Peso de aproximación (peso_aprox) para Y / Grises [{peso_aprox_y_def}]: "
        ).strip()
        peso_aprox_y = float(pa_y_str) if pa_y_str else peso_aprox_y_def

        pd_y_str = input(
            f"Pesos de detalle para Y / Grises [{pesos_det_y_def}]: "
        ).strip()
        pesos_det_y = (
            _parsear_lista_pesos(pd_y_str) if pd_y_str else pesos_det_y_def
        )

        if not es_color:
            return [delta_y], [peso_aprox_y], [pesos_det_y]

        d_c_str = input(
            f"Delta_base para Crominancia Cb, Cr [{delta_c_def}]: "
        ).strip()
        delta_c = float(d_c_str) if d_c_str else delta_c_def

        pa_c_str = input(
            f"Peso de aproximación (peso_aprox) para Cb, Cr [{peso_aprox_c_def}]: "
        ).strip()
        peso_aprox_c = float(pa_c_str) if pa_c_str else peso_aprox_c_def

        pd_c_str = input(
            f"Pesos de detalle para Cb, Cr [{pesos_det_c_def}]: "
        ).strip()
        pesos_det_c = (
            _parsear_lista_pesos(pd_c_str) if pd_c_str else pesos_det_c_def
        )

        return (
            [delta_y, delta_c, delta_c],
            [peso_aprox_y, peso_aprox_c, peso_aprox_c],
            [pesos_det_y, pesos_det_c, pesos_det_c],
        )

    if not es_color:
        return [delta_y_def], [peso_aprox_y_def], [pesos_det_y_def]

    return (
        [delta_y_def, delta_c_def, delta_c_def],
        [peso_aprox_y_def, peso_aprox_c_def, peso_aprox_c_def],
        [pesos_det_y_def, pesos_det_c_def, pesos_det_c_def],
    )


def cuantizar_bloque_zona_muerta(bloque, paso):
    """
    Cuantizador escalar uniforme con zona muerta de ancho 2 * paso centrada en cero:
    q[n] = sgn(X[n]) * floor(|X[n]| / paso).
    """
    return (np.sign(bloque) * np.floor(np.abs(bloque) / paso)).astype(int)


def descuantizar_bloque_zona_muerta(bloque_q, paso, delta_rec=0.5):
    """
    Restituye el punto medio de cada intervalo de cuantización (Proposición 4.11):
    X_rec[n] = paso * (q[n] + sgn(q[n]) * 0.5) si q[n] != 0, y 0 si q[n] == 0.
    """
    return np.where(
        bloque_q != 0,
        paso * (bloque_q + np.sign(bloque_q) * delta_rec),
        0.0,
    )


def cuantizacion_ponderada(
    coeficientes, delta_base, pesos_detalle, peso_aprox=1.0
):
    coefs_cuantizados = []
    lista_plana = []
    dimensiones_subbandas = []

    # 1. Cuantización de la Aproximación (Nivel más grueso V_{j0})
    aprox = np.array(coeficientes[0], dtype=float)
    paso_aprox = delta_base * peso_aprox
    aprox_q = cuantizar_bloque_zona_muerta(aprox, paso_aprox)

    coefs_cuantizados.append(aprox_q.tolist())
    lista_plana.extend(aprox_q.flatten().tolist())
    dimensiones_subbandas.append(('aprox', aprox_q.shape))

    # 2. Cuantización de los Detalles (W_{j0}, ..., W_1)
    total_niveles = len(coeficientes) - 1
    for i, detalles in enumerate(coeficientes[1:]):
        cH = np.array(detalles[0], dtype=float)
        cV = np.array(detalles[1], dtype=float)
        cD = np.array(detalles[2], dtype=float)

        j_actual = total_niveles - i
        idx_peso = max(0, len(pesos_detalle) - j_actual)
        peso_H, peso_V, peso_D = _obtener_pesos_subbanda(
            pesos_detalle[idx_peso]
        )

        cH_q = cuantizar_bloque_zona_muerta(cH, delta_base * peso_H)
        cV_q = cuantizar_bloque_zona_muerta(cV, delta_base * peso_V)
        cD_q = cuantizar_bloque_zona_muerta(cD, delta_base * peso_D)

        coefs_cuantizados.append((cH_q.tolist(), cV_q.tolist(), cD_q.tolist()))
        lista_plana.extend(
            cH_q.flatten().tolist()
            + cV_q.flatten().tolist()
            + cD_q.flatten().tolist()
        )
        dimensiones_subbandas.append(('detalle', cH_q.shape))

    return coefs_cuantizados, lista_plana, dimensiones_subbandas


def descuantizacion_ponderada(
    coefs_cuantizados, delta_base, pesos_detalle, peso_aprox=1.0, delta_rec=0.5
):
    coefs_descuantizados = []

    # 1. Descuantización de la Aproximación
    aprox_q = np.array(coefs_cuantizados[0], dtype=float)
    paso_aprox = delta_base * peso_aprox
    aprox_rec = descuantizar_bloque_zona_muerta(
        aprox_q, paso_aprox, delta_rec
    ).tolist()
    coefs_descuantizados.append(aprox_rec)

    # 2. Descuantización de los Detalles
    total_niveles = len(coefs_cuantizados) - 1
    for i, detalles_q in enumerate(coefs_cuantizados[1:]):
        cH_q = np.array(detalles_q[0], dtype=float)
        cV_q = np.array(detalles_q[1], dtype=float)
        cD_q = np.array(detalles_q[2], dtype=float)

        j_actual = total_niveles - i
        idx_peso = max(0, len(pesos_detalle) - j_actual)
        peso_H, peso_V, peso_D = _obtener_pesos_subbanda(
            pesos_detalle[idx_peso]
        )

        cH_rec = descuantizar_bloque_zona_muerta(
            cH_q, delta_base * peso_H, delta_rec
        ).tolist()
        cV_rec = descuantizar_bloque_zona_muerta(
            cV_q, delta_base * peso_V, delta_rec
        ).tolist()
        cD_rec = descuantizar_bloque_zona_muerta(
            cD_q, delta_base * peso_D, delta_rec
        ).tolist()

        coefs_descuantizados.append((cH_rec, cV_rec, cD_rec))

    return coefs_descuantizados


def reconstruir_estructura_coefs(lista_plana_mosaico, dimensiones_subbandas):
    coefs_cuantizados = []
    idx = 0
    for tipo, shape in dimensiones_subbandas:
        filas, cols = shape
        cantidad = filas * cols
        if tipo == 'aprox':
            bloque = np.array(
                lista_plana_mosaico[idx : idx + cantidad], dtype=int
            ).reshape((filas, cols))
            coefs_cuantizados.append(bloque.tolist())
            idx += cantidad
        else:
            cH = np.array(
                lista_plana_mosaico[idx : idx + cantidad], dtype=int
            ).reshape((filas, cols))
            idx += cantidad
            cV = np.array(
                lista_plana_mosaico[idx : idx + cantidad], dtype=int
            ).reshape((filas, cols))
            idx += cantidad
            cD = np.array(
                lista_plana_mosaico[idx : idx + cantidad], dtype=int
            ).reshape((filas, cols))
            idx += cantidad
            coefs_cuantizados.append((cH.tolist(), cV.tolist(), cD.tolist()))
    return coefs_cuantizados