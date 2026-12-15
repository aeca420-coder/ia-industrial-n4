"""Motor del Núcleo 3. Se conservan sus reglas, prioridades y tres estados.
Adaptación de carga: los pares JSON se convierten a tuplas sin cambiar su significado.
"""
from copy import deepcopy
import json
from pathlib import Path
CLASES = ("Normal", "Posible anomalía")
acciones = {'revision_prioritaria': 'Priorizar una revisión humana de las evidencias del escenario.', 'revision_temperatura': 'Revisar la alerta de temperatura y contrastar su fuente.', 'revision_vibracion': 'Revisar la alerta de vibración y contrastar su fuente.', 'completar_informacion': 'Completar la información faltante antes de cerrar la valoración.', 'contrastar_fuentes': 'Revisar la discrepancia CNN/LSTM y contrastar fuentes, sin diagnosticar.', 'seguimiento_rutinario': 'Mantener seguimiento educativo si no prevalece otra recomendación.', 'revisar_evidencia_neuronal': 'Revisar las evidencias de las dos clasificaciones neuronales.'}

def validar_reglas(reglas):
    ids = [r['id'] for r in reglas]
    assert len(ids) == len(set(ids)), 'Identificadores repetidos'
    for r in reglas:
        assert r['condiciones'] and isinstance(r['prioridad'], int)
        assert isinstance(r['conclusion'], str)
        assert all(isinstance(c,tuple) and len(c)==2 and c[1] is not None for c in r['condiciones'])
        # Las recomendaciones son terminales: nunca se usan como premisas.
        assert not any(k in acciones for k,v in r['condiciones'])

def clave_regla(r):
    return (-r['prioridad'], -len(r['condiciones']), r['id'])

def normalizar_hechos(datos):
    base = deepcopy(datos)
    for campo in ('alerta_temperatura','alerta_vibracion'):
        valor = base.get(campo)
        if valor is not None and type(valor) is not bool:
            raise ValueError(campo + ' debe ser True, False o None')
        base[campo] = valor
    for campo in ('cnn_resultado','lstm_resultado'):
        valor = base.get(campo)
        if valor is not None and valor not in CLASES:
            raise ValueError(campo + ': etiqueta no permitida')
        base[campo] = valor
    base['datos_incompletos'] = any(base[c] is None for c in (
        'alerta_temperatura','alerta_vibracion','cnn_resultado','lstm_resultado'))
    return base

def evaluar_condicion(condicion, memoria):
    clave, esperado = condicion
    observado = memoria.get(clave)
    if observado is None:
        return None
    return observado == esperado

def evaluar_conjuncion(estados):
    if any(x is False for x in estados):
        return False
    if any(x is None for x in estados):
        return None
    return True

def estado_con_soporte(clave, esperado, memoria, reglas, camino=()):
    # Para el análisis final se distingue una conclusión refutada por sus reglas
    # de una conclusión que no pudo comprobarse por falta de información.
    if clave in memoria:
        return evaluar_condicion((clave,esperado),memoria)
    if clave in camino:
        return None
    productoras = [r for r in reglas if r['conclusion']==clave]
    if not productoras:
        return None
    estados = [evaluar_conjuncion([estado_con_soporte(k,v,memoria,reglas,camino+(clave,))
                                    for k,v in r['condiciones']]) for r in productoras]
    verdad = True if any(e is True for e in estados) else (None if any(e is None for e in estados) else False)
    return None if verdad is None else verdad == esperado

def inferencia_adelante(hechos_iniciales, reglas):
    memoria = normalizar_hechos(hechos_iniciales)
    origenes = {k: {'tipo':'entrada', 'valor':v} for k,v in memoria.items() if v is not None}
    activadas, historial, candidatos = set(), [], []
    while True:
        agenda = [r for r in reglas if r['id'] not in activadas and
                  evaluar_conjuncion([evaluar_condicion(c,memoria) for c in r['condiciones']]) is True]
        if not agenda:
            break
        r = min(agenda, key=clave_regla)
        activadas.add(r['id'])
        evento = {'regla':r['id'], 'condiciones':[{'hecho':k,'esperado':v,'observado':memoria.get(k)}
                    for k,v in r['condiciones']], 'conclusion':r['conclusion'], 'prioridad':r['prioridad'],
                    'tipo':'candidata' if r['grupo'] else 'inferencia'}
        historial.append(evento)
        if r['grupo']:
            candidatos.append(r)
        elif r['conclusion'] not in memoria:
            memoria[r['conclusion']] = True
            origenes[r['conclusion']] = {'tipo':'regla','regla':r['id'],'condiciones':r['condiciones']}
    # Se resuelven las propuestas tras alcanzar el punto fijo; una prioridad alta
    # descubierta en un segundo encadenamiento puede reemplazar una propuesta previa.
    ordenados = sorted(candidatos,key=clave_regla)
    ganadora = ordenados[0] if ordenados else None
    if ganadora:
        memoria[ganadora['conclusion']] = True
        origenes[ganadora['conclusion']] = {'tipo':'regla','regla':ganadora['id'],'condiciones':ganadora['condiciones']}
    descartadas = [r for r in ordenados if ganadora and r['conclusion'] != ganadora['conclusion']]
    conflicto = {'ganadora':ganadora['id'] if ganadora else None,
                'seleccion':ganadora['conclusion'] if ganadora else None,
                'descartadas':[r['id'] for r in descartadas],
                'criterio':'prioridad descendente, especificidad descendente e id ascendente',
                'hay_alternativas_distintas':bool(descartadas)}
    desconocidas = [{'regla':r['id'],'condiciones':[k for k,v in r['condiciones']
                       if estado_con_soporte(k,v,memoria,reglas) is None]}
                    for r in reglas if r['id'] not in activadas and
                    evaluar_conjuncion([estado_con_soporte(k,v,memoria,reglas) for k,v in r['condiciones']]) is None]
    return {'hechos':memoria,'historial':historial,'origenes':origenes,
            'activadas':[e['regla'] for e in historial],
            'candidatas':[r['conclusion'] for r in ordenados],
            'seleccion':ganadora['conclusion'] if ganadora else None,
            'conflicto':conflicto,'no_evaluables':desconocidas}

def inferencia_atras(objetivo, hechos_iniciales, reglas, visitados=None):
    base = normalizar_hechos(hechos_iniciales)
    def probar(clave, esperado=True, camino=()):
        if clave in base:
            estado = evaluar_condicion((clave,esperado),base)
            return {'objetivo':clave,'esperado':esperado,'estado':estado,'origen':'entrada','valor':base[clave]}
        if clave in camino:
            return {'objetivo':clave,'estado':None,'origen':'ciclo detectado'}
        opciones = sorted([r for r in reglas if r['conclusion']==clave],key=clave_regla)
        if esperado is not True or not opciones:
            return {'objetivo':clave,'estado':None,'origen':'sin evidencia'}
        intentos = []
        for r in opciones:
            ramas = [probar(k,v,camino+(clave,)) for k,v in r['condiciones']]
            estado = evaluar_conjuncion([p['estado'] for p in ramas])
            prueba = {'regla':r['id'],'estado':estado,'premisas':ramas}
            intentos.append(prueba)
            if estado is True:
                return {'objetivo':clave,'estado':True,'regla':r['id'],'premisas':ramas,'intentos':intentos}
        estado = None if any(p['estado'] is None for p in intentos) else False
        return {'objetivo':clave,'estado':estado,'intentos':intentos}
    prueba_objetivo = probar(objetivo)
    # Comprobar el objetivo no equivale a aceptarlo si hay una alternativa prioritaria.
    candidatos = []
    for r in reglas:
        if r['grupo']:
            pruebas = [probar(k,v) for k,v in r['condiciones']]
            if evaluar_conjuncion([p['estado'] for p in pruebas]) is True:
                candidatos.append(r)
    ganadora = min(candidatos,key=clave_regla) if candidatos else None
    return {'objetivo':objetivo,'respaldado':prueba_objetivo['estado'],
            'seleccionada':bool(ganadora and ganadora['conclusion']==objetivo) if objetivo in acciones else None,
            'ruta_principal':ganadora['conclusion'] if ganadora else None,'prueba':prueba_objetivo}

def explicar(conclusion, resultado, nivel=0, camino=()):
    prefijo = '  '*nivel
    origen = resultado['origenes'].get(conclusion)
    if origen is None:
        return [prefijo + conclusion + ': sin evidencia o propuesta no seleccionada.']
    if origen['tipo']=='entrada':
        return [prefijo + f"{conclusion} = {origen['valor']!r} (hecho de entrada)"]
    if conclusion in camino:
        return [prefijo+conclusion+': ciclo detenido.']
    texto = [prefijo+f"{conclusion} por {origen['regla']}"]
    for clave,valor in origen['condiciones']:
        texto.append(prefijo+f'  Condición: {clave} = {valor!r}')
        texto.extend(explicar(clave,resultado,nivel+1,camino+(conclusion,)))
    return texto

def cargar_reglas(ruta):
    reglas = json.loads(Path(ruta).read_text(encoding='utf-8'))
    if not isinstance(reglas, list) or not reglas:
        raise ValueError('La base de reglas está vacía o no es una lista')
    adaptadas = deepcopy(reglas)
    for regla in adaptadas:
        regla['condiciones'] = [tuple(c) for c in regla['condiciones']]
    validar_reglas(adaptadas)
    return adaptadas
