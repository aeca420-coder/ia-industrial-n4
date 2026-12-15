"""Pruebas unitarias con dobles explícitos; NO son pruebas de los modelos reales."""
from copy import deepcopy
from pathlib import Path
from fastapi.testclient import TestClient
from main import crear_app
from motor import cargar_reglas,inferencia_adelante
from pruebas_servicio import construir_solicitud

class DoblePredictores:
    version_tf='DOBLE UNITARIO: sin TensorFlow'
    def predecir(self,imagen,secuencia):
        return .9,.8

if __name__=='__main__':
    s=construir_solicitud()
    app=crear_app(DoblePredictores())
    with TestClient(app) as c:
        assert c.get('/salud').status_code==200
        r=c.post('/predecir',json=s)
        assert r.status_code==200 and r.json()['recomendacion']=='revision_prioritaria'
        r=c.post('/predecir',json={**s,'alerta_vibracion':None})
        assert r.json()['recomendacion']=='completar_informacion'
        assert r.json()['hechos']['alerta_vibracion'] is None
        for entrada in [{**s,'imagen':[[[.5]]]},{**s,'alerta_temperatura':'true'},
                        {**s,'secuencia':[[2,2,2]]*10},
                        {**s,'imagen':[[[True]]*32]*32}]:
            r=c.post('/predecir',json=entrada)
            assert r.status_code==422 and 'recomendacion' not in r.json()
    reglas=cargar_reglas(Path(__file__).parent/'reglas_mejoradas.json')
    conf={'equipo':'Prueba','alerta_temperatura':True,'alerta_vibracion':True,
          'cnn_resultado':'Normal','lstm_resultado':'Normal'}
    res=inferencia_adelante(conf,reglas)
    assert res['seleccion']=='revision_prioritaria' and 'R12' in res['conflicto']['descartadas']
    print('Pruebas unitarias de contrato y motor aprobadas con DOBLES explícitos.')
    print('Pendiente en este entorno: inferencia TensorFlow real y pruebas HTTPS.')
