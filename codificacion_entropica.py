from collections import Counter
import heapq
import math


def codificacion_rle(lista_plana):
    """
    Fundamento en la tesis: Sección 4.1.4 (pág. 74), Sección 5.4.1 (pág. 93)
    y Sección 5.7.4 (pág. 100). Agrupa rachas maximales de k ceros consecutivos
    en pares (0, k) y coeficientes no nulos v != 0 en pares (v, 1).
    """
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
    """
    Fundamento en la tesis: Sección 5.5, Etapa 1 (pág. 93). Expansión exacta
    de los pares RLE a la secuencia unidimensional de índices enteros.
    """
    lista_plana = []
    for valor, cantidad in pares_rle:
        if valor == 0:
            lista_plana.extend([0] * cantidad)
        else:
            lista_plana.append(valor)
    return lista_plana


def codificacion_huffman(pares_rle):
    """
    Fundamento en la tesis: Sección 4.1.2 (Definición 4.4 de Entropía de Shannon y
    Teorema 4.6, págs. 70-71), Sección 4.1.3 (Algoritmo de Huffman, Lema 4.8,
    págs. 72-73), Sección 5.4 (Ecuaciones 5.8-5.9, pág. 92) y Sección 5.7.4 (pág. 100).
    """
    total = len(pares_rle)
    conteo = Counter(pares_rle)
    probs = {simbolo: cuenta / total for simbolo, cuenta in conteo.items()}
    entropia = sum(p * math.log2(1.0 / p) for p in probs.values() if p > 0)

    heap = [
        (prob, idx, simbolo) for idx, (simbolo, prob) in enumerate(probs.items())
    ]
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
        diccionario[arbol] = '0'
    else:
        pila = [(arbol, '')]
        while pila:
            nodo, prefijo = pila.pop()
            if isinstance(nodo, list):
                pila.append((nodo[1], prefijo + '0'))
                pila.append((nodo[0], prefijo + '1'))
            else:
                diccionario[nodo] = prefijo

    cadena_bits = ''.join(diccionario[s] for s in pares_rle)
    longitud_media = sum(probs[s] * len(diccionario[s]) for s in probs)
    return cadena_bits, diccionario, entropia, longitud_media


def decodificacion_huffman(cadena_bits, diccionario):
    """
    Fundamento en la tesis: Definición 4.2 (Condición del Prefijo, pág. 69) y
    Sección 5.5, Etapa 1 (pág. 93).
    """
    diccionario_inverso = {
        codigo: simbolo for simbolo, codigo in diccionario.items()
    }
    pares_decodificados = []
    prefijo = ''

    for bit in cadena_bits:
        prefijo += bit
        if prefijo in diccionario_inverso:
            pares_decodificados.append(diccionario_inverso[prefijo])
            prefijo = ''

    if prefijo != '':
        raise ValueError(
            "Error en la decodificación: quedaron bits sin decodificar."
        )

    return pares_decodificados
