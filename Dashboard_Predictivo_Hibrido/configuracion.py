
from pathlib import Path
import json
import joblib
import xgboost as xgb

# ==========================================
# CONFIGURACIÓN DE VARIABLES DEL MODELO
# Proyecto: Dashboard Predictivo Híbrido
# ==========================================

# Variables categóricas originales
CATEGORIAS = {

    "fami_cuartoshogar": [
        "Cinco", "Cuatro", "Diez o más", "Dos", "Nueve",
        "Ocho", "Seis", "Seis o mas", "Siete", "Tres", "Uno"
    ],

    "fami_educacionmadre": [
        "Educación profesional completa",
        "Educación profesional incompleta",
        "Ninguno", "No Aplica", "No sabe", "Postgrado",
        "Primaria completa", "Primaria incompleta",
        "Secundaria (Bachillerato) completa",
        "Secundaria (Bachillerato) incompleta",
        "Técnica o tecnológica completa",
        "Técnica o tecnológica incompleta"
    ],

    "fami_educacionpadre": [
        "Educación profesional completa",
        "Educación profesional incompleta",
        "Ninguno", "No Aplica", "No sabe", "Postgrado",
        "Primaria completa", "Primaria incompleta",
        "Secundaria (Bachillerato) completa",
        "Secundaria (Bachillerato) incompleta",
        "Técnica o tecnológica completa",
        "Técnica o tecnológica incompleta"
    ],

    "fami_estratovivienda": [
        "Estrato 1", "Estrato 2", "Estrato 3",
        "Estrato 4", "Estrato 5", "Estrato 6",
        "Sin Estrato"
    ],

    "fami_personashogar": [
        "1 a 2", "3 a 4", "5 a 6", "7 a 8", "9 o más",
        "Cinco", "Cuatro", "Diez", "Doce o más", "Dos",
        "Nueve", "Ocho", "Once", "Seis", "Siete",
        "Tres", "Una"
    ],

    "fami_tieneautomovil": ["No", "Si"],
    "fami_tienecomputador": ["No", "Si"],
    "fami_tieneinternet": ["No", "Si"],
    "fami_tienelavadora": ["No", "Si"],

    "cole_area_ubicacion": ["RURAL", "URBANO"],
    "cole_bilingue": ["N", "S"],

    "cole_caracter": [
        "ACADÉMICO", "NO APLICA",
        "TÉCNICO", "TÉCNICO/ACADÉMICO"
    ],

    "cole_jornada": [
        "COMPLETA", "MAÑANA", "NOCHE",
        "SABATINA", "TARDE", "UNICA"
    ],

    "cole_naturaleza": ["NO OFICIAL", "OFICIAL"],
    "cole_sede_principal": ["N", "S"],
    "estu_genero": ["F", "M"]
}

# Variables numéricas: límites observados en entrenamiento
RANGOS_NUMERICOS = {
    "anio": {
        "min": 2014,
        "max": 2022,
        "default": 2022
    },
    "edad_modelo": {
        "min": 10.0,
        "max": 74.0,
        "default": 18.0
    }
}

# Orden original de las 18 variables
COLUMNAS_ENTRADA = [
    "fami_cuartoshogar",
    "fami_educacionmadre",
    "fami_educacionpadre",
    "fami_estratovivienda",
    "fami_personashogar",
    "fami_tieneautomovil",
    "fami_tienecomputador",
    "fami_tieneinternet",
    "fami_tienelavadora",
    "cole_area_ubicacion",
    "cole_bilingue",
    "cole_caracter",
    "cole_jornada",
    "cole_naturaleza",
    "cole_sede_principal",
    "estu_genero",
    "anio",
    "edad_modelo"
]

CLASES_DESEMPENO = ["Alto", "Bajo", "Medio"]

# ==========================================
# RUTAS DE LOS COMPONENTES RECUPERADOS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
CARPETA_ARTEFACTOS = BASE_DIR / "artefactos_dashboard_recuperados"

RUTA_PREPROCESAMIENTO = CARPETA_ARTEFACTOS / "preprocesamiento.joblib"
RUTA_SELECCION_LASSO = CARPETA_ARTEFACTOS / "seleccion_lasso.joblib"
RUTA_MODELO = CARPETA_ARTEFACTOS / "modelo_xgboost.json"
RUTA_COLUMNAS = CARPETA_ARTEFACTOS / "columnas_entrada.json"
RUTA_CLASES = CARPETA_ARTEFACTOS / "clases.json"

# ==========================================
# CARGA DE COMPONENTES ENTRENADOS
# ==========================================

def cargar_componentes():

    archivos = [
        RUTA_PREPROCESAMIENTO,
        RUTA_SELECCION_LASSO,
        RUTA_MODELO,
        RUTA_COLUMNAS,
        RUTA_CLASES
    ]

    for archivo in archivos:
        if not archivo.exists():
            raise FileNotFoundError(
                f"No se encontró el archivo: {archivo}"
            )

    preprocesamiento = joblib.load(RUTA_PREPROCESAMIENTO)
    seleccion_lasso = joblib.load(RUTA_SELECCION_LASSO)

    modelo = xgb.XGBClassifier()
    modelo.load_model(str(RUTA_MODELO))

    with open(RUTA_COLUMNAS, "r", encoding="utf-8") as archivo:
        columnas_archivo = json.load(archivo)

    with open(RUTA_CLASES, "r", encoding="utf-8") as archivo:
        clases = json.load(archivo)

    if columnas_archivo != COLUMNAS_ENTRADA:
        raise ValueError(
            "Las columnas del artefacto no coinciden "
            "con la configuración original."
        )

    if len(clases) != 3:
        raise ValueError("El archivo de clases no contiene tres clases.")

    if modelo.n_features_in_ != 77:
        raise ValueError(
            f"Se esperaban 77 características y se encontraron "
            f"{modelo.n_features_in_}."
        )

    return {
        "preprocesamiento": preprocesamiento,
        "seleccion_lasso": seleccion_lasso,
        "modelo": modelo,
        "columnas_entrada": columnas_archivo,
        "clases": clases
    }
