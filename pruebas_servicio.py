"""Pruebas locales y P1-P7. Los tiempos remotos se miden en el cliente HTTP."""
from pathlib import Path
from datetime import datetime, timezone
from statistics import mean
from time import perf_counter
from urllib.parse import urlparse
from copy import deepcopy
import json
import numpy as np
from motor import cargar_reglas,inferencia_adelante

BASE=Path(__file__).resolve().parent

def construir_solicitud():
    rng=np.random.default_rng(42)
    imagen=rng.normal(.10,.03,(32,32))
    imagen[8:24,8:24]+=.45
    imagen[10:22,15:17]+=.35
    secuencia=rng.normal(.4,.05,(10,3))
    secuencia[5:9,0]+=.25
    secuencia[5:9,1]+=.20
    return {'imagen':np.clip(imagen,0,1)[...,None].tolist(),
            'secuencia':np.clip(secuencia,0,1).tolist(),
            'alerta_temperatura':True,'alerta_vibracion':True}

def firma(r):
    return {k:r[k] for k in ['clasificacion_cnn','clasificacion_lstm','puntuaciones',
                            'hechos','reglas_aplicadas','recomendacion','conflicto']}

def probar_local(destino='evidencias_locales.json'):
    from fastapi.testclient import TestClient
    from main import app
    solicitud=construir_solicitud()
    with TestClient(app) as cliente:
        salud=cliente.get('/salud')
        assert salud.status_code==200 and salud.json()['modelos']=='Cargados'
        pred=cliente.post('/predecir',json=solicitud)
        assert pred.status_code==200
        resultado=pred.json()
        assert resultado['recomendacion'] and resultado['reglas_aplicadas']
        # Comprobaci�n independiente de las salidas neuronales frente al endpoint.
        pc,pl=app.state.predictores.predecir(np.array(solicitud['imagen'],dtype=np.float32),
                                          np.array(solicitud['secuencia'],dtype=np.float32))
        assert resultado['puntuaciones']=={'cnn':pc,'lstm':pl}
        mala=cliente.post('/predecir',json={**solicitud,'imagen':[[[.5]]]})
        assert mala.status_code==422 and 'recomendacion' not in mala.json()
    evidencia={'fecha_utc':datetime.now(timezone.utc).isoformat(),'ambito':'Colab/TestClient, sin Internet',
               'salud':salud.json(),'solicitud':solicitud,'resultado':resultado,
               'pruebas':[{'prueba':'salud','http':200,'cumple':True},
                           {'prueba':'prediccion','http':200,'cumple':True},
                           {'prueba':'dimensiones incorrectas','http':422,'cumple':True}]}
    Path(destino).write_text(json.dumps(evidencia,ensure_ascii=False,indent=2),encoding='utf-8')
    return evidencia

def probar_nube(url,referencia_local,destino='evidencias_nube.json'):
    import requests
    host=urlparse(url)
    if host.scheme!='https' or not host.netloc or host.hostname in ('localhost','127.0.0.1','testserver'):
        raise ValueError('Indica la URL HTTPS real del servicio publicado')
    url=url.rstrip('/')
    solicitud=referencia_local['solicitud']
    filas=[]
    def registrar(prueba,verifica,esperado,obtenido,cumple):
        fila={'Prueba':prueba,'Verifica':verifica,'Resultado esperado':esperado,
              'Resultado obtenido':obtenido,'Cumple':bool(cumple)}
        filas.append(fila)
        print(json.dumps(fila,ensure_ascii=False))
    cliente=requests.Session()
    # Las expectativas se declaran antes de enviar cada consulta.
    print('P1 esperado: HTTP 200, modelos Cargados y motor disponible.')
    inicio=perf_counter()
    r=cliente.get(url+'/salud',timeout=180)
    primera_consulta=perf_counter()-inicio
    r.raise_for_status()
    salud=r.json()
    registrar('P1. Disponibilidad','RF-01','HTTP 200 y modelos cargados',
              {'http':r.status_code,**salud},r.status_code==200 and salud.get('modelos')=='Cargados')
    print('P2 esperado: HTTP 200, etiquetas, hechos, reglas, recomendaci�n y explicaci�n.')
    r=cliente.post(url+'/predecir',json=solicitud,timeout=180)
    r.raise_for_status()
    resultado=r.json()
    claves={'clasificacion_cnn','clasificacion_lstm','hechos','reglas_aplicadas','recomendacion','explicacion'}
    registrar('P2. Funcionamiento','RF-02, RNF-01','Respuesta completa y recomendaci�n trazable',
              resultado,claves<=resultado.keys() and bool(resultado.get('explicacion')))
    # P3 del caso exige igualdad de etiquetas y recomendaci�n. No requiere igualdad
    # binaria de flotantes entre hardware distinto; se conservan las puntuaciones
    # completas en P2 para inspecci�n independiente.
    campos_p3=('clasificacion_cnn','clasificacion_lstm','recomendacion')
    esperado_p3={k:referencia_local['resultado'][k] for k in campos_p3}
    obtenido_p3={k:resultado[k] for k in campos_p3}
    registrar('P3. Coherencia local-nube','RF-02',esperado_p3,
              obtenido_p3,obtenido_p3==esperado_p3)
    reglas=cargar_reglas(BASE/'reglas_mejoradas.json')
    for nombre,t,v in [('Sin alertas',False,False),('Solo temperatura',True,False)]:
        hechos={'equipo':'Motor industrial A','alerta_temperatura':t,'alerta_vibracion':v,
                'cnn_resultado':referencia_local['resultado']['clasificacion_cnn'],
                'lstm_resultado':referencia_local['resultado']['clasificacion_lstm']}
        esperado=inferencia_adelante(hechos,reglas)['seleccion'] or 'revision_humana_sin_regla'
        print('P4',nombre,'esperado ANTES de enviar:',esperado)
        r=cliente.post(url+'/predecir',json={**solicitud,'alerta_temperatura':t,'alerta_vibracion':v},timeout=180)
        r.raise_for_status()
        obtenido=r.json()['recomendacion']
        registrar('P4. '+nombre,'RF-02; reglas N3',esperado,obtenido,obtenido==esperado)
    print('P5 esperado: HTTP 422 sin recomendaci�n en todos los casos inv�lidos.')
    negativas=deepcopy(solicitud['imagen']); negativas[0][0][0]=-.1
    superiores=deepcopy(solicitud['secuencia']); superiores[0][0]=1.1
    variantes=[{**solicitud,'imagen':[[[.5]]]},
               {**solicitud,'secuencia':[[.4,.4,.4]]},
               {**solicitud,'imagen':negativas},{**solicitud,'secuencia':superiores},
               {**solicitud,'alerta_temperatura':'true'}]
    invalidas=[]
    for entrada in variantes:
        r=cliente.post(url+'/predecir',json=entrada,timeout=180)
        invalidas.append({'http':r.status_code,'sin_recomendacion':'recomendacion' not in r.json()})
    registrar('P5. Validaci�n','RF-03','Cinco solicitudes rechazadas con HTTP 422',invalidas,
              all(x['http']==422 and x['sin_recomendacion'] for x in invalidas))
    print('P6 esperado: tres respuestas iguales a la firma del resultado inicial.')
    repeticiones=[]
    for _ in range(3):
        r=cliente.post(url+'/predecir',json=solicitud,timeout=180); r.raise_for_status()
        repeticiones.append(firma(r.json())==firma(resultado))
    registrar('P6. Consistencia','RNF-02','Tres resultados id�nticos',repeticiones,all(repeticiones))
    print('P7 esperado: cinco consultas HTTP 200; media caliente <= 5 segundos; registrar m�nimo y m�ximo.')
    tiempos=[]
    for _ in range(5):
        inicio=perf_counter()
        r=cliente.post(url+'/predecir',json=solicitud,timeout=180); r.raise_for_status()
        tiempos.append(perf_counter()-inicio)
    resumen={'consultas':len(tiempos),'segundos':tiempos,'media':mean(tiempos),
             'minimo':min(tiempos),'maximo':max(tiempos),'objetivo_media_segundos':5.0,
             'primera_consulta_salud_segundos':primera_consulta,
             'medicion':'Cliente HTTP en Colab; incluye comunicaci�n por Internet. Cinco consultas tras las pruebas anteriores, con servicio caliente.'}
    registrar('P7. Tiempo de respuesta','RNF-03','Cinco consultas y media caliente <= 5 s',resumen,
              len(tiempos)==5 and mean(tiempos)<=5)
    evidencia={'fecha_utc':datetime.now(timezone.utc).isoformat(),'url':url,
               'ambito':'Servicio p�blico HTTPS consultado desde el cliente',
               'salud':salud,'tabla':filas,'latencia':resumen,'solicitud':solicitud,
               'resultado':resultado,'cumplidas':sum(f['Cumple'] for f in filas),'total':len(filas)}
    Path(destino).write_text(json.dumps(evidencia,ensure_ascii=False,indent=2),encoding='utf-8')
    return evidencia

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--url')
    args=parser.parse_args()
    if args.url:
        ref=json.loads(Path('evidencias_locales.json').read_text(encoding='utf-8'))
        probar_nube(args.url,ref)
    else:
        probar_local()

