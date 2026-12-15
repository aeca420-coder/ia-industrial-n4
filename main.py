"""API de la plantilla N4 adaptada a la base de reglas real del Núcleo 3.

Se reemplaza el motor de conjuntos del ejemplo por el motor de hechos con valores.
Las reglas JSON, los pesos y el umbral de las redes se conservan sin modificar.
"""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES','-1')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','1')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
import hashlib
import platform
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, StrictBool, Field
from motor import cargar_reglas, inferencia_adelante, explicar, acciones

BASE=Path(__file__).resolve().parent
VERSION='1.0.0'
UMBRAL=0.5

class Solicitud(BaseModel):
    model_config=ConfigDict(extra='forbid')
    imagen:list=Field(min_length=32,max_length=32)
    secuencia:list=Field(min_length=10,max_length=10)
    alerta_temperatura:StrictBool | None
    alerta_vibracion:StrictBool | None

def validar_arreglo(valor,forma):
    try:
        original=np.asarray(valor)
        if original.dtype.kind not in 'fiu':
            raise ValueError('Se requieren valores numéricos, no cadenas ni booleanos')
        a=original.astype(np.float32)
        if a.shape!=forma or not np.isfinite(a).all() or (a<0).any() or (a>1).any():
            raise ValueError('Dimensiones o valores incorrectos: '+str(forma)+' y rango [0,1]')
        return a
    except (ValueError,TypeError,OverflowError) as exc:
        raise HTTPException(status_code=422,detail=str(exc)) from exc

class PredictoresTensorFlow:
    def __init__(self):
        import tensorflow as tf
        self.version_tf=tf.__version__
        self.cnn=tf.keras.models.load_model(BASE/'cnn_seleccionada.keras',compile=False,safe_mode=True)
        self.lstm=tf.keras.models.load_model(BASE/'lstm_seleccionada.keras',compile=False,safe_mode=True)
        if tuple(self.cnn.input_shape[1:])!=(32,32,1) or tuple(self.lstm.input_shape[1:])!=(10,3):
            raise ValueError('Los modelos no tienen las dimensiones del caso')
        self.lock=Lock()
    def predecir(self,imagen,secuencia):
        with self.lock:
            pc=float(self.cnn(imagen[None],training=False).numpy().ravel()[0])
            pl=float(self.lstm(secuencia[None],training=False).numpy().ravel()[0])
        return pc,pl

def crear_app(predictores=None):
    @asynccontextmanager
    async def ciclo(app):
        # Si faltan TensorFlow o los archivos, el arranque falla; no se simulan modelos.
        app.state.predictores=predictores if predictores is not None else PredictoresTensorFlow()
        app.state.reglas=cargar_reglas(BASE/'reglas_mejoradas.json')
        yield
    app=FastAPI(title='Sistema inteligente industrial',version=VERSION,lifespan=ciclo,
                description='Prototipo académico con datos sintéticos. Requiere validación técnica humana.')
    @app.get('/')
    @app.get('/salud')
    def salud():
        return {'estado':'Disponible','modelos':'Cargados','sistema_experto':'Disponible',
                'version_servicio':VERSION,'python':platform.python_version(),
                'tensorflow':app.state.predictores.version_tf,'numero_reglas':len(app.state.reglas),
                'reglas_sha256':hashlib.sha256((BASE/'reglas_mejoradas.json').read_bytes()).hexdigest()}
    @app.post('/predecir')
    def predecir(datos:Solicitud):
        imagen=validar_arreglo(datos.imagen,(32,32,1))
        secuencia=validar_arreglo(datos.secuencia,(10,3))
        try:
            pc,pl=app.state.predictores.predecir(imagen,secuencia)
            if not all(np.isfinite(p) and 0<=p<=1 for p in (pc,pl)):
                raise ValueError('Salida neuronal no válida')
        except Exception as exc:
            raise HTTPException(status_code=503,detail='No se pudo completar la inferencia') from exc
        cnn='Posible anomalía' if pc>=UMBRAL else 'Normal'
        lstm='Posible anomalía' if pl>=UMBRAL else 'Normal'
        hechos={'equipo':'Motor industrial A','cnn_resultado':cnn,'lstm_resultado':lstm,
                'alerta_temperatura':datos.alerta_temperatura,'alerta_vibracion':datos.alerta_vibracion}
        r=inferencia_adelante(hechos,app.state.reglas)
        recomendacion=r['seleccion'] or 'revision_humana_sin_regla'
        return {'clasificacion_cnn':cnn,'clasificacion_lstm':lstm,
                'puntuaciones':{'cnn':pc,'lstm':pl},'umbral':UMBRAL,
                'hechos':r['hechos'],'reglas_aplicadas':r['historial'],
                'recomendacion':recomendacion,
                'descripcion':acciones.get(recomendacion,'Solicitar revisión humana de la información.'),
                'explicacion':explicar(recomendacion,r),'conflicto':r['conflicto'],
                'reglas_no_evaluables':r['no_evaluables'],
                'validacion':'Pendiente de validación técnica humana; datos sintéticos independientes.'}
    return app

app=crear_app()
