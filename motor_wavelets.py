"""
Módulo principal de compresión de imágenes mediante Transformada Rápida de Wavelet (FWT-2D).
Implementa exactamente las etapas desarrolladas en los Capítulos 5 y 6 de la tesis:
    "Teoría de Wavelets y su Aplicación en el Procesamiento de Imágenes"
    Autor: Luis Carpanchay

Etapas incluidas:
  1. Preprocesamiento: desplazamiento de nivel (-128 / +128) y transformación RGB <-> YCbCr (ICT).
  2. Análisis y síntesis FWT-2D separable:
       - Base ortonormal de Haar (p = 1, L = 2).
       - Base ortonormal de Daubechies 2 (p = 2, L = 4) con filtros de frontera y
         precondicionamiento/poscondicionamiento de Cohen, Daubechies y Vial (1993).
  3. Cuantización escalar ponderada por subbandas con zona muerta y descuantización por punto medio.
  4. Codificación y decodificación entrópica sin pérdida mediante RLE y Código de Huffman.
  5. Métricas de evaluación: CR, MSE, PSNR y SSIM (ventanas de 8x8).
"""

import heapq
import math
from collections import Counter
import numpy as np
from PIL import Image


# =============================================================================
# 1. PREPROCESAMIENTO: DESPLAZAMIENTO DE NIVEL Y ESPACIO DE COLOR (CAP. 5.1.1)
# =============================================================================

def rgb_a_ycbcr(canales_rgb):
    R = np.array(canales_rgb[0], dtype=float) - 128.0
    G = np.array(canales_rgb[1], dtype=float) - 128.0
    B = np.array(canales_rgb[2], dtype=float) - 128.0

    Y = 0.299 * R + 0.587 * G + 0.114 * B
    Cb = -0.169 * R - 0.331 * G + 0.500 * B
    Cr = 0.500 * R - 0.419 * G - 0.081 * B
    return [Y.tolist(), Cb.tolist(), Cr.tolist()]


def ycbcr_a_rgb(canales_ycbcr):
    Y = np.array(canales_ycbcr[0], dtype=float)
    Cb = np.array(canales_ycbcr[1], dtype=float)
    Cr = np.array(canales_ycbcr[2], dtype=float)

    R = Y + 1.402 * Cr + 128.0
    G = Y - 0.34413 * Cb - 0.71414 * Cr + 128.0
    B = Y + 1.772 * Cb + 128.0
    return [R.tolist(), G.tolist(), B.tolist()]


# =============================================================================
# 2. TRANSFORMADA RÁPIDA DE WAVELET: HAAR (CAP. 5.2.1 Y 5.5)
# =============================================================================

def filtros_haar():
    h = [1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)]
    g = [1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0)]
    return h, g


def descomposicion_haar(senal, h, g):
    N = len(senal)
    L = len(h)
    mitad = N // 2
    a = [0.0] * mitad
    d = [0.0] * mitad

    for p in range(mitad):
        for k in range(L):
            idx = (2 * p + L - 1 - k) % N
            a[p] += h[k] * senal[idx]
            d[p] += g[k] * senal[idx]
    return a, d


def transponer(matriz):
    return [list(columna) for columna in zip(*matriz)]


def descomposicion_haar_2d(matriz, h, g):
    # 1. Filtrado por filas
    filas_transformadas = []
    for fila in matriz:
        a, d = descomposicion_haar(fila, h, g)
        filas_transformadas.append(a + d)

    # 2. Filtrado por columnas
    columnas = transponer(filas_transformadas)
    columnas_transformadas = []
    for col in columnas:
        a, d = descomposicion_haar(col, h, g)
        columnas_transformadas.append(a + d)

    matriz_transformada = transponer(columnas_transformadas)
    mitad_N = len(matriz) // 2
    mitad_M = len(matriz[0]) // 2

    cA = [f[:mitad_M] for f in matriz_transformada[:mitad_N]]
    cH = [f[mitad_M:] for f in matriz_transformada[:mitad_N]]
    cV = [f[:mitad_M] for f in matriz_transformada[mitad_N:]]
    cD = [f[mitad_M:] for f in matriz_transformada[mitad_N:]]
    return cA, (cH, cV, cD)


def reconstruccion_haar(a, d, h, g):
    N = len(a) * 2
    L = len(h)
    mitad = len(a)

    # Interpolación mediante intercalado de ceros
    a_interp = [0.0] * N
    d_interp = [0.0] * N
    for p in range(mitad):
        a_interp[2 * p] = a[p]
        d_interp[2 * p] = d[p]

    senal_reconstruida = [0.0] * N
    for p in range(N):
        for k in range(L):
            idx = (p - k) % N
            senal_reconstruida[p] += (
                a_interp[idx] * h[L - 1 - k]
                + d_interp[idx] * g[L - 1 - k]
            )
    return senal_reconstruida


def reconstruccion_haar_2d(cA, detalles, h, g):
    cH, cV, cD = detalles
    mitad_sup = [cA[i] + cH[i] for i in range(len(cA))]
    mitad_inf = [cV[i] + cD[i] for i in range(len(cV))]
    matriz_transformada = mitad_sup + mitad_inf

    # 1. Síntesis por columnas
    columnas_rec = []
    for col in transponer(matriz_transformada):
        mitad = len(col) // 2
        columnas_rec.append(reconstruccion_haar(col[:mitad], col[mitad:], h, g))

    # 2. Síntesis por filas
    matriz_reconstruida = []
    for fila in transponer(columnas_rec):
        mitad = len(fila) // 2
        matriz_reconstruida.append(
            reconstruccion_haar(fila[:mitad], fila[mitad:], h, g)
        )
    return matriz_reconstruida


# =============================================================================
# 3. TRANSFORMADA RÁPIDA DE WAVELET: DAUBECHIES 2 CDV (CAP. 5.2.2 Y 5.5)
# =============================================================================

def parametros_db2():
    """Devuelve la tupla de filtros interiores, submatrices de borde y matrices CDV."""
    s3 = math.sqrt(3.0)
    den = 4.0 * math.sqrt(2.0)
    m0_int = [(1.0 + s3) / den, (3.0 + s3) / den, (3.0 - s3) / den, (1.0 - s3) / den]
    g_int = [-m0_int[3], m0_int[2], -m0_int[1], m0_int[0]]

    H_izq = [
        [0.60333251, 0.69089553, -0.39831299, 0.0, 0.0],
        [0.03751746, 0.45732766, 0.85008810, 0.22382035, -0.12922274],
    ]
    G_izq = [
        [-0.79654351, 0.54639271, -0.25879224, 0.0, 0.0],
        [0.01003722, 0.12235104, 0.22742811, -0.83660292, 0.48301292],
    ]
    H_der = [
        [0.44314905, 0.76755667, 0.37495533, 0.19015142, -0.19423341],
        [0.0, 0.0, 0.23038904, 0.43489700, 0.87050875],
    ]
    G_der = [
        [0.23155760, 0.40106952, -0.71758000, -0.36390696, 0.37171897],
        [0.0, 0.0, -0.53982250, 0.80142296, -0.25751292],
    ]
    A_izq = [
        [0.32489402, 0.03715808],
        [0.0, 1.00144548],
    ]
    A_izq_inv = [
        [3.07792671, -0.11420478],
        [0.0, 0.99855660],
    ]
    A_der = [
        [1.08984303, 0.0],
        [-0.80081330, 2.09629292],
    ]
    A_der_inv = [
        [0.91756332, 0.0],
        [0.35052206, 0.47703257],
    ]
    return (m0_int, g_int, H_izq, G_izq, H_der, G_der, A_izq, A_izq_inv, A_der, A_der_inv)


def precondicionar_db2_1d(senal, params_db2):
    A_izq, A_der = params_db2[6], params_db2[8]
    s = list(senal)
    N = len(s)

    s[0], s[1] = (
        A_izq[0][0] * s[0] + A_izq[0][1] * s[1],
        A_izq[1][0] * s[0] + A_izq[1][1] * s[1],
    )
    s[N - 2], s[N - 1] = (
        A_der[0][0] * s[N - 2] + A_der[0][1] * s[N - 1],
        A_der[1][0] * s[N - 2] + A_der[1][1] * s[N - 1],
    )
    return s


def poscondicionar_db2_1d(senal, params_db2):
    A_izq_inv, A_der_inv = params_db2[7], params_db2[9]
    s = list(senal)
    N = len(s)

    s[0], s[1] = (
        A_izq_inv[0][0] * s[0] + A_izq_inv[0][1] * s[1],
        A_izq_inv[1][0] * s[0] + A_izq_inv[1][1] * s[1],
    )
    s[N - 2], s[N - 1] = (
        A_der_inv[0][0] * s[N - 2] + A_der_inv[0][1] * s[N - 1],
        A_der_inv[1][0] * s[N - 2] + A_der_inv[1][1] * s[N - 1],
    )
    return s


def descomposicion_db2_1d(senal, params_db2):
    m0_int, g_int, H_izq, G_izq, H_der, G_der = params_db2[:6]
    N = len(senal)
    mitad = N // 2
    a = [0.0] * mitad
    d = [0.0] * mitad

    # 1. Frontera izquierda (p = 0, 1)
    for l in range(5):
        a[0] += H_izq[0][l] * senal[l]
        a[1] += H_izq[1][l] * senal[l]
        d[0] += G_izq[0][l] * senal[l]
        d[1] += G_izq[1][l] * senal[l]

    # 2. Región interior (p = 2, ..., mitad - 3)
    for p in range(2, mitad - 2):
        base = 2 * p - 1
        for k in range(4):
            a[p] += m0_int[k] * senal[base + k]
            d[p] += g_int[k] * senal[base + k]

    # 3. Frontera derecha (p = mitad - 2, mitad - 1)
    for l in range(5):
        idx = N - 5 + l
        a[mitad - 2] += H_der[0][l] * senal[idx]
        a[mitad - 1] += H_der[1][l] * senal[idx]
        d[mitad - 2] += G_der[0][l] * senal[idx]
        d[mitad - 1] += G_der[1][l] * senal[idx]
    return a, d


def reconstruccion_db2_1d(a, d, params_db2):
    m0_int, g_int, H_izq, G_izq, H_der, G_der = params_db2[:6]
    mitad = len(a)
    N = mitad * 2
    senal_rec = [0.0] * N

    # 1. Contribución transpuesta de la frontera izquierda
    for l in range(5):
        senal_rec[l] += H_izq[0][l] * a[0] + H_izq[1][l] * a[1]
        senal_rec[l] += G_izq[0][l] * d[0] + G_izq[1][l] * d[1]

    # 2. Contribución transpuesta de la región interior
    for p in range(2, mitad - 2):
        base = 2 * p - 1
        for k in range(4):
            senal_rec[base + k] += m0_int[k] * a[p] + g_int[k] * d[p]

    # 3. Contribución transpuesta de la frontera derecha
    for l in range(5):
        idx = N - 5 + l
        senal_rec[idx] += (
            H_der[0][l] * a[mitad - 2] + H_der[1][l] * a[mitad - 1]
        )
        senal_rec[idx] += (
            G_der[0][l] * d[mitad - 2] + G_der[1][l] * d[mitad - 1]
        )
    return senal_rec


def precondicionar_db2_2d(matriz, params_db2):
    filas = [precondicionar_db2_1d(f, params_db2) for f in matriz]
    cols = [precondicionar_db2_1d(c, params_db2) for c in transponer(filas)]
    return transponer(cols)


def poscondicionar_db2_2d(matriz, params_db2):
    cols = [poscondicionar_db2_1d(c, params_db2) for c in transponer(matriz)]
    filas = [poscondicionar_db2_1d(f, params_db2) for f in transponer(cols)]
    return filas


def descomposicion_db2_2d(matriz, params_db2):
    filas_transformadas = []
    for fila in matriz:
        a, d = descomposicion_db2_1d(fila, params_db2)
        filas_transformadas.append(a + d)

    columnas_transformadas = []
    for col in transponer(filas_transformadas):
        a, d = descomposicion_db2_1d(col, params_db2)
        columnas_transformadas.append(a + d)

    matriz_transformada = transponer(columnas_transformadas)
    mitad_N = len(matriz) // 2
    mitad_M = len(matriz[0]) // 2

    cA = [f[:mitad_M] for f in matriz_transformada[:mitad_N]]
    cH = [f[mitad_M:] for f in matriz_transformada[:mitad_N]]
    cV = [f[:mitad_M] for f in matriz_transformada[mitad_N:]]
    cD = [f[mitad_M:] for f in matriz_transformada[mitad_N:]]
    return cA, (cH, cV, cD)


def reconstruccion_db2_2d(cA, detalles, params_db2):
    cH, cV, cD = detalles
    mitad_sup = [cA[i] + cH[i] for i in range(len(cA))]
    mitad_inf = [cV[i] + cD[i] for i in range(len(cV))]
    matriz_transformada = mitad_sup + mitad_inf

    columnas_rec = []
    for col in transponer(matriz_transformada):
        mitad = len(col) // 2
        columnas_rec.append(reconstruccion_db2_1d(col[:mitad], col[mitad:], params_db2))

    matriz_reconstruida = []
    for fila in transponer(columnas_rec):
        mitad = len(fila) // 2
        matriz_reconstruida.append(
            reconstruccion_db2_1d(fila[:mitad], fila[mitad:], params_db2)
        )
    return matriz_reconstruida


# --- Descomposición y reconstrucción multinivel (1D/2D -> lista [cA_j0, (cH_j0, cV_j0, cD_j0), ..., (cH_1, cV_1, cD_1)]) ---

def fwt2d_multinivel(bloque, niveles, base="haar", usar_precond=True):
    """Aplica j0 niveles de FWT-2D sobre un bloque cuadrado T x T."""
    actual = [list(fila) for fila in bloque]
    if base == "haar":
        h, g = filtros_haar()
        detalles_stack = []
        for _ in range(niveles):
            actual, det = descomposicion_haar_2d(actual, h, g)
            detalles_stack.append(det)
        return [actual] + list(reversed(detalles_stack))

    if base == "db2":
        params = parametros_db2()
        if usar_precond:
            actual = precondicionar_db2_2d(actual, params)
        detalles_stack = []
        for _ in range(niveles):
            if len(actual) < 8 or len(actual[0]) < 8:
                raise ValueError("Db2 con filtros de frontera requiere N_j >= 8 en cada nivel.")
            actual, det = descomposicion_db2_2d(actual, params)
            detalles_stack.append(det)
        return [actual] + list(reversed(detalles_stack))

    raise ValueError(f"Base no soportada: {base}")


def ifwt2d_multinivel(coeficientes, base="haar", usar_precond=True):
    """Invierte la cascada multirresolución [cA_j0, det_j0, ..., det_1]."""
    actual = [list(fila) for fila in coeficientes[0]]
    if base == "haar":
        h, g = filtros_haar()
        for det in coeficientes[1:]:
            actual = reconstruccion_haar_2d(actual, det, h, g)
        return actual

    if base == "db2":
        params = parametros_db2()
        for det in coeficientes[1:]:
            actual = reconstruccion_db2_2d(actual, det, params)
        if usar_precond:
            actual = poscondicionar_db2_2d(actual, params)
        return actual

    raise ValueError(f"Base no soportada: {base}")


# =============================================================================
# 4. CUANTIZACIÓN PONDERADA CON ZONA MUERTA Y DESCUANTIZACIÓN (CAP. 5.3 Y 5.5)
# =============================================================================

# Parámetros de referencia experimental definidos en la Sección 5.3 de la tesis
PESOS_LUMINANCIA = {
    "delta_base": 8.0,
    "peso_aprox": 2.0,
    "pesos_detalle": [(2.0, 2.0, 2.0), (1.0, 1.0, 2.0), (3.25, 4.0, 4.0)],  # [w_3+, w_2, w_1]
}

PESOS_CROMINANCIA = {
    "delta_base": 16.0,
    "peso_aprox": 1.0,
    "pesos_detalle": [(1.0, 1.0, 1.0), (2.0, 2.0, 2.0), (4.0, 4.0, 4.0)],  # [w_3+, w_2, w_1]
}


def _obtener_pesos_subbanda(peso):
    if isinstance(peso, (tuple, list)):
        return float(peso[0]), float(peso[1]), float(peso[2])
    p = float(peso)
    return p, p, p


def cuantizar_bloque_zona_muerta(bloque, paso):
    return (np.sign(bloque) * np.floor(np.abs(bloque) / paso)).astype(int)


def descuantizar_bloque_zona_muerta(bloque_q, paso, delta_rec=0.5):
    return np.where(
        bloque_q != 0,
        paso * (bloque_q + np.sign(bloque_q) * delta_rec),
        0.0,
    )


def cuantizacion_ponderada(coeficientes, delta_base, pesos_detalle, peso_aprox=1.0):
    coefs_cuantizados = []
    lista_plana = []
    dimensiones_subbandas = []

    # 1. Cuantización de la aproximación (escala más gruesa V_{j0})
    aprox = np.array(coeficientes[0], dtype=float)
    aprox_q = cuantizar_bloque_zona_muerta(aprox, delta_base * peso_aprox)
    coefs_cuantizados.append(aprox_q.tolist())
    lista_plana.extend(aprox_q.flatten().tolist())
    dimensiones_subbandas.append(("aprox", aprox_q.shape))

    # 2. Cuantización de los detalles (W_{j0}, ..., W_1)
    total_niveles = len(coeficientes) - 1
    for i, detalles in enumerate(coeficientes[1:]):
        cH = np.array(detalles[0], dtype=float)
        cV = np.array(detalles[1], dtype=float)
        cD = np.array(detalles[2], dtype=float)

        j_actual = total_niveles - i
        idx_peso = max(0, len(pesos_detalle) - j_actual)
        peso_H, peso_V, peso_D = _obtener_pesos_subbanda(pesos_detalle[idx_peso])

        cH_q = cuantizar_bloque_zona_muerta(cH, delta_base * peso_H)
        cV_q = cuantizar_bloque_zona_muerta(cV, delta_base * peso_V)
        cD_q = cuantizar_bloque_zona_muerta(cD, delta_base * peso_D)

        coefs_cuantizados.append((cH_q.tolist(), cV_q.tolist(), cD_q.tolist()))
        lista_plana.extend(
            cH_q.flatten().tolist()
            + cV_q.flatten().tolist()
            + cD_q.flatten().tolist()
        )
        dimensiones_subbandas.append(("detalle", cH_q.shape))

    return coefs_cuantizados, lista_plana, dimensiones_subbandas


def reconstruir_estructura_y_descuantizar(
    lista_plana, dimensiones_subbandas, delta_base, pesos_detalle, peso_aprox=1.0, delta_rec=0.5
):
    coefs_rec = []
    pos = 0
    total_niveles = len(dimensiones_subbandas) - 1

    for idx_sub, (tipo, shape) in enumerate(dimensiones_subbandas):
        h, w = shape
        n_elem = h * w
        if tipo == "aprox":
            bloque_q = np.array(lista_plana[pos : pos + n_elem], dtype=int).reshape((h, w))
            pos += n_elem
            bloque_r = descuantizar_bloque_zona_muerta(
                bloque_q, delta_base * peso_aprox, delta_rec
            )
            coefs_rec.append(bloque_r.tolist())
        else:
            j_actual = total_niveles - (idx_sub - 1)
            idx_peso = max(0, len(pesos_detalle) - j_actual)
            peso_H, peso_V, peso_D = _obtener_pesos_subbanda(pesos_detalle[idx_peso])

            cH_q = np.array(lista_plana[pos : pos + n_elem], dtype=int).reshape((h, w))
            pos += n_elem
            cV_q = np.array(lista_plana[pos : pos + n_elem], dtype=int).reshape((h, w))
            pos += n_elem
            cD_q = np.array(lista_plana[pos : pos + n_elem], dtype=int).reshape((h, w))
            pos += n_elem

            cH_r = descuantizar_bloque_zona_muerta(cH_q, delta_base * peso_H, delta_rec)
            cV_r = descuantizar_bloque_zona_muerta(cV_q, delta_base * peso_V, delta_rec)
            cD_r = descuantizar_bloque_zona_muerta(cD_q, delta_base * peso_D, delta_rec)
            coefs_rec.append((cH_r.tolist(), cV_r.tolist(), cD_r.tolist()))

    return coefs_rec


# =============================================================================
# 5. CODIFICACIÓN ENTRÓPICA: RLE Y HUFFMAN (CAP. 5.4 Y 5.5)
# =============================================================================

def codificacion_rle(lista_plana):
    pares_rle = []
    ceros = 0
    for valor in lista_plana:
        if valor == 0:
            ceros += 1
        else:
            if ceros > 0:
                pares_rle.append((0, ceros))
                ceros = 0
            pares_rle.append((int(valor), 1))
    if ceros > 0:
        pares_rle.append((0, ceros))
    return pares_rle


def decodificacion_rle(pares_rle):
    lista_plana = []
    for valor, cantidad in pares_rle:
        if valor == 0:
            lista_plana.extend([0] * cantidad)
        else:
            lista_plana.append(valor)
    return lista_plana


def codificacion_huffman(pares_rle):
    total = len(pares_rle)
    conteo = Counter(pares_rle)
    probs = {s: cuenta / total for s, cuenta in conteo.items()}
    entropia = sum(p * math.log2(1.0 / p) for p in probs.values() if p > 0)

    # Cola de prioridad para agrupar los dos nodos de menor probabilidad
    heap = [(prob, idx, s) for idx, (s, prob) in enumerate(probs.items())]
    heapq.heapify(heap)
    contador = len(probs)

    while len(heap) > 1:
        p1, _, n1 = heapq.heappop(heap)
        p2, _, n2 = heapq.heappop(heap)
        heapq.heappush(heap, (p1 + p2, contador, [n1, n2]))
        contador += 1

    arbol = heap[0][2]
    diccionario = {}
    if not isinstance(arbol, list):
        diccionario[arbol] = "0"
    else:
        pila = [(arbol, "")]
        while pila:
            nodo, prefijo = pila.pop()
            if isinstance(nodo, list):
                pila.append((nodo[1], prefijo + "0"))
                pila.append((nodo[0], prefijo + "1"))
            else:
                diccionario[nodo] = prefijo

    cadena_bits = "".join(diccionario[s] for s in pares_rle)
    longitud_media = sum(probs[s] * len(diccionario[s]) for s in probs)
    return cadena_bits, diccionario, entropia, longitud_media


def decodificacion_huffman(cadena_bits, diccionario):
    diccionario_inverso = {
        codigo: simbolo for simbolo, codigo in diccionario.items()
    }
    pares_decodificados = []
    prefijo = ""
    for bit in cadena_bits:
        prefijo += bit
        if prefijo in diccionario_inverso:
            pares_decodificados.append(diccionario_inverso[prefijo])
            prefijo = ""
    return pares_decodificados


# =============================================================================
# 6. MÉTRICAS DE EVALUACIÓN (CAP. 6.1)
# =============================================================================

def calcular_mse(orig, rec):
    o = np.asarray(orig, dtype=float)
    r = np.asarray(rec, dtype=float)
    return float(np.mean((o - r) ** 2))


def calcular_psnr(mse):
    if mse <= 0.0:
        return float("inf")
    return float(10.0 * math.log10((255.0 ** 2) / mse))


def _ssim_canal_8x8(img1, img2):
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    a = np.asarray(img1, dtype=float)
    b = np.asarray(img2, dtype=float)
    h, w = a.shape
    h_blk = (h // 8) * 8
    w_blk = (w // 8) * 8
    a = a[:h_blk, :w_blk].reshape(h_blk // 8, 8, w_blk // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    b = b[:h_blk, :w_blk].reshape(h_blk // 8, 8, w_blk // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)

    mu_x = a.mean(axis=1)
    mu_y = b.mean(axis=1)
    var_x = a.var(axis=1)
    var_y = b.var(axis=1)
    cov_xy = ((a - mu_x[:, None]) * (b - mu_y[:, None])).mean(axis=1)

    num = (2.0 * mu_x * mu_y + c1) * (2.0 * cov_xy + c2)
    den = (mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2)
    return float(np.mean(num / den))


def calcular_ssim(orig, rec):
    o = np.asarray(orig, dtype=float)
    r = np.asarray(rec, dtype=float)
    if o.ndim == 2:
        return _ssim_canal_8x8(o, r)
    return float(np.mean([_ssim_canal_8x8(o[:, :, c], r[:, :, c]) for c in range(o.shape[2])]))


# =============================================================================
# 7. PIPELINE COMPLETO POR MOSAICOS SOBRE IMÁGENES DIGITALES (CAP. 5 Y 6)
# =============================================================================

def cargar_imagen(ruta):
    """Carga una imagen conservando escala de grises ('L') o color ('RGB')."""
    im = Image.open(ruta)
    if im.mode in ("1", "L", "I", "F"):
        arr = np.array(im.convert("L"), dtype=np.uint8)
        return arr, False
    arr = np.array(im.convert("RGB"), dtype=np.uint8)
    # Si los 3 canales son idénticos, tratar como escala de grises (1 canal)
    if np.array_equal(arr[:, :, 0], arr[:, :, 1]) and np.array_equal(arr[:, :, 1], arr[:, :, 2]):
        return arr[:, :, 0], False
    return arr, True


def _rellenar_simetrico(canal, T):
    h, w = canal.shape
    pad_h = (T - (h % T)) % T
    pad_w = (T - (w % T)) % T
    if pad_h == 0 and pad_w == 0:
        return canal, h, w
    return np.pad(canal, ((0, pad_h), (0, pad_w)), mode="reflect"), h, w


def procesar_canal(canal_2d, T, niveles, base, cfg_cuant, usar_precond=True):
    """Comprime y reconstruye un canal 2D ya desplazado/centrado por mosaicos T x T."""
    arr = np.asarray(canal_2d, dtype=float)
    arr_pad, h_orig, w_orig = _rellenar_simetrico(arr, T)
    H, W = arr_pad.shape
    n_filas_m = H // T
    n_cols_m = W // T

    delta_base = cfg_cuant["delta_base"]
    peso_aprox = cfg_cuant["peso_aprox"]
    pesos_detalle = cfg_cuant["pesos_detalle"]

    secuencia_canal = []
    dims_por_mosaico = None
    matriz_q_visual = np.zeros((H, W), dtype=int)

    for fm in range(n_filas_m):
        for cm in range(n_cols_m):
            bloque = arr_pad[fm * T : (fm + 1) * T, cm * T : (cm + 1) * T].tolist()
            coefs = fwt2d_multinivel(bloque, niveles, base=base, usar_precond=usar_precond)
            coefs_q, lista_plana, dims = cuantizacion_ponderada(
                coefs, delta_base, pesos_detalle, peso_aprox=peso_aprox
            )
            secuencia_canal.extend(lista_plana)
            dims_por_mosaico = dims

            # Guardar mapa de ceros/no-ceros en disposición estándar de subbandas
            m_blk = np.array(coefs_q[0], dtype=int)
            for cH_q, cV_q, cD_q in coefs_q[1:]:
                sup = np.hstack([m_blk, np.array(cH_q, dtype=int)])
                inf = np.hstack([np.array(cV_q, dtype=int), np.array(cD_q, dtype=int)])
                m_blk = np.vstack([sup, inf])
            matriz_q_visual[fm * T : (fm + 1) * T, cm * T : (cm + 1) * T] = m_blk

    # Codificación y decodificación entrópica RLE + Huffman
    pares_rle = codificacion_rle(secuencia_canal)
    cadena_bits, diccionario, entropia, long_media = codificacion_huffman(pares_rle)

    # Decodificación exacta
    pares_dec = decodificacion_huffman(cadena_bits, diccionario)
    secuencia_dec = decodificacion_rle(pares_dec)

    # Descuantización y reconstrucción inversa por mosaicos
    rec_pad = np.zeros((H, W), dtype=float)
    tam_mosaico_vec = T * T
    idx_m = 0
    for fm in range(n_filas_m):
        for cm in range(n_cols_m):
            sub_vec = secuencia_dec[idx_m * tam_mosaico_vec : (idx_m + 1) * tam_mosaico_vec]
            idx_m += 1
            coefs_rec = reconstruir_estructura_y_descuantizar(
                sub_vec, dims_por_mosaico, delta_base, pesos_detalle, peso_aprox=peso_aprox
            )
            bloque_rec = ifwt2d_multinivel(coefs_rec, base=base, usar_precond=usar_precond)
            rec_pad[fm * T : (fm + 1) * T, cm * T : (cm + 1) * T] = np.array(bloque_rec, dtype=float)

    return {
        "reconstruido": rec_pad[:h_orig, :w_orig],
        "bits": len(cadena_bits),
        "pares_rle": pares_rle,
        "entropia": entropia,
        "longitud_media": long_media,
        "porc_ceros": 100.0 * sum(1 for v in secuencia_canal if v == 0) / len(secuencia_canal),
        "mapa_cuantizado": matriz_q_visual[:h_orig, :w_orig],
    }


def comprimir_y_evaluar_imagen(ruta_o_array, base="haar", T=64, niveles=3, usar_precond=True):
    """Ejecuta el pipeline completo sobre una imagen y devuelve la reconstrucción y métricas."""
    if isinstance(ruta_o_array, str):
        img_orig, es_color = cargar_imagen(ruta_o_array)
    else:
        img_orig = np.asarray(ruta_o_array, dtype=np.uint8)
        es_color = img_orig.ndim == 3 and img_orig.shape[2] == 3

    L = 2 if base == "haar" else 4
    j_max = int(round(math.log2(T))) - int(round(math.log2(L)))
    if niveles > j_max:
        raise ValueError(
            f"Para base '{base}' (L={L}) y mosaico T={T}, la profundidad máxima admisible es j_max={j_max}."
        )

    if es_color:
        canales_rgb = [img_orig[:, :, 0], img_orig[:, :, 1], img_orig[:, :, 2]]
        Y, Cb, Cr = rgb_a_ycbcr(canales_rgb)
        res_Y = procesar_canal(Y, T, niveles, base, PESOS_LUMINANCIA, usar_precond=usar_precond)
        res_Cb = procesar_canal(Cb, T, niveles, base, PESOS_CROMINANCIA, usar_precond=usar_precond)
        res_Cr = procesar_canal(Cr, T, niveles, base, PESOS_CROMINANCIA, usar_precond=usar_precond)

        R_rec, G_rec, B_rec = ycbcr_a_rgb([
            res_Y["reconstruido"],
            res_Cb["reconstruido"],
            res_Cr["reconstruido"],
        ])
        img_rec = np.clip(
            np.rint(np.stack([R_rec, G_rec, B_rec], axis=-1)), 0, 255
        ).astype(np.uint8)

        bits_totales = res_Y["bits"] + res_Cb["bits"] + res_Cr["bits"]
        bits_orig = img_orig.shape[0] * img_orig.shape[1] * 3 * 8
        mapa_q = res_Y["mapa_cuantizado"]
        pares_rle_y = res_Y["pares_rle"]
        porc_ceros = res_Y["porc_ceros"]
    else:
        canal_desp = img_orig.astype(float) - 128.0
        res_Y = procesar_canal(canal_desp, T, niveles, base, PESOS_LUMINANCIA, usar_precond=usar_precond)
        img_rec = np.clip(np.rint(res_Y["reconstruido"] + 128.0), 0, 255).astype(np.uint8)

        bits_totales = res_Y["bits"]
        bits_orig = img_orig.shape[0] * img_orig.shape[1] * 8
        mapa_q = res_Y["mapa_cuantizado"]
        pares_rle_y = res_Y["pares_rle"]
        porc_ceros = res_Y["porc_ceros"]

    cr = bits_orig / float(bits_totales)
    mse = calcular_mse(img_orig, img_rec)
    psnr = calcular_psnr(mse)
    ssim = calcular_ssim(img_orig, img_rec)

    return {
        "original": img_orig,
        "reconstruida": img_rec,
        "es_color": es_color,
        "CR": cr,
        "MSE": mse,
        "PSNR": psnr,
        "SSIM": ssim,
        "bits_comprimidos": bits_totales,
        "bits_originales": bits_orig,
        "porc_ceros_Y": porc_ceros,
        "mapa_cuantizado_Y": mapa_q,
        "pares_rle_Y": pares_rle_y,
    }
