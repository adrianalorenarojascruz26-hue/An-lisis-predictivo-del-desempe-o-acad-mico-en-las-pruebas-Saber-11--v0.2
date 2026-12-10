
# ==========================================
# CONFIGURACIÓN DE VARIABLES DEL MODELO
# Proyecto: Dashboard Predictivo Híbrido
# ==========================================

# Variables categóricas y sus categorías originales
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

# Clases de desempeño
CLASES_DESEMPENO = ["Alto", "Bajo", "Medio"]
