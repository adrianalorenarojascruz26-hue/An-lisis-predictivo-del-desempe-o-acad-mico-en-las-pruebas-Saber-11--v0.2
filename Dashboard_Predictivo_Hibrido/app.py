
# ==========================================
# DASHBOARD PREDICTIVO HÍBRIDO
# Saber 11 - Departamento del Meta
# ==========================================

# Limitar hilos de bibliotecas numéricas
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import re
import unicodedata
from io import BytesIO

import streamlit as st
import pandas as pd
import plotly.express as px

from configuracion import (
    CATEGORIAS,
    RANGOS_NUMERICOS,
    COLUMNAS_ENTRADA,
    cargar_componentes
)


# ==========================================
# CONFIGURACIÓN GENERAL
# ==========================================

st.set_page_config(
    page_title="Dashboard Predictivo Híbrido",
    page_icon="🎓",
    layout="wide"
)

COLORES_DESEMPENO = {
    "Alto": "#16A34A",
    "Medio": "#EAB308",
    "Bajo": "#DC2626"
}


# ==========================================
# CARGA DE LOS COMPONENTES ENTRENADOS
# ==========================================

@st.cache_resource
def obtener_componentes():
    return cargar_componentes()


try:
    componentes = obtener_componentes()

    preprocesamiento = componentes["preprocesamiento"]
    seleccion_lasso = componentes["seleccion_lasso"]
    modelo = componentes["modelo"]
    columnas_entrada = componentes["columnas_entrada"]
    clases = componentes["clases"]

except Exception as error:
    st.error("No fue posible cargar los componentes del modelo.")
    st.exception(error)
    st.stop()


# ==========================================
# FUNCIÓN CENTRAL DE PREDICCIÓN
# ==========================================

def preparar_datos(datos):
    """
    Aplica las transformaciones originales:
    1. Preprocesamiento.
    2. Selección LASSO.
    """

    datos = datos[columnas_entrada].copy()

    datos_preprocesados = preprocesamiento.transform(datos)

    datos_seleccionados = seleccion_lasso.transform(
        datos_preprocesados
    )

    return datos_seleccionados


def ejecutar_prediccion(datos):
    """
    Ejecuta el modelo XGBoost recuperado.
    Devuelve clases y probabilidades.
    """

    datos_transformados = preparar_datos(datos)

    predicciones_codificadas = modelo.predict(
        datos_transformados
    )

    predicciones = [
        clases[int(valor)]
        for valor in predicciones_codificadas
    ]

    probabilidades = modelo.predict_proba(
        datos_transformados
    )

    tabla_probabilidades = pd.DataFrame(
        probabilidades,
        columns=clases,
        index=datos.index
    )

    return predicciones, tabla_probabilidades


# ==========================================
# ENCABEZADO PRINCIPAL
# ==========================================

st.title("🎓 Panel Predictivo Híbrido")

st.subheader(
    "Análisis y predicción del desempeño académico "
    "de estudiantes Saber 11 del departamento del Meta"
)

st.divider()


# ==========================================
# INDICADORES DEL MODELO
# ==========================================

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Modelo predictivo", "XGBoost")

with col2:
    st.metric("Variables de entrada", len(columnas_entrada))

with col3:
    st.metric("F1-macro", "0.5142")

st.info(
    "Esta herramienta presenta estimaciones del modelo "
    "predictivo. Sus resultados no sustituyen los resultados "
    "oficiales de las pruebas Saber 11."
)

st.success(
    "Componentes del modelo XGBoost cargados correctamente."
)

st.caption(
    "Preprocesamiento → Selección LASSO → Clasificación XGBoost"
)

st.divider()


# ==========================================
# PREDICCIÓN INDIVIDUAL
# ==========================================

st.sidebar.header("🎓 Predicción individual")

ejecutar_prediccion_individual = False
datos_estudiante = {}

with st.sidebar.form("formulario_prediccion"):

    st.subheader("Información del estudiante")

    for columna in columnas_entrada:

        if columna in CATEGORIAS:

            datos_estudiante[columna] = st.selectbox(
                columna.replace("_", " ").capitalize(),
                options=CATEGORIAS[columna],
                key=f"individual_{columna}"
            )

        elif columna in RANGOS_NUMERICOS:

            rango = RANGOS_NUMERICOS[columna]

            valor = st.number_input(
                columna.replace("_", " ").capitalize(),
                min_value=float(rango["min"]),
                max_value=float(rango["max"]),
                value=float(rango["default"]),
                step=1.0,
                key=f"individual_{columna}"
            )

            if columna == "anio":
                valor = int(valor)

            datos_estudiante[columna] = valor

    ejecutar_prediccion_individual = st.form_submit_button(
        "🔍 Predecir desempeño"
    )


# ==========================================
# RESULTADO INDIVIDUAL
# ==========================================

if ejecutar_prediccion_individual:

    try:
        datos = pd.DataFrame(
            [datos_estudiante],
            columns=columnas_entrada
        )

        resultados, probabilidades = ejecutar_prediccion(datos)

        resultado = resultados[0]

        st.header("Resultado de la predicción")

        st.success(
            f"Desempeño académico estimado: **{resultado}**"
        )

        tabla_probabilidades = pd.DataFrame({
            "Desempeño": clases,
            "Probabilidad": probabilidades.iloc[0][clases].values
        })

        tabla_probabilidades["Porcentaje"] = (
            tabla_probabilidades["Probabilidad"] * 100
        ).round(2)

        st.subheader("Probabilidad estimada por clase")

        figura = px.bar(
            tabla_probabilidades,
            x="Desempeño",
            y="Probabilidad",
            color="Desempeño",
            color_discrete_map=COLORES_DESEMPENO,
            text=tabla_probabilidades["Porcentaje"].apply(
                lambda valor: f"{valor:.2f}%"
            ),
            title="Probabilidad estimada por nivel de desempeño"
        )

        figura.update_layout(
            template="plotly_white",
            xaxis_title="Nivel de desempeño",
            yaxis_title="Probabilidad",
            yaxis_tickformat=".0%",
            showlegend=False,
            height=400
        )

        figura.update_traces(
            textposition="outside",
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Probabilidad: %{y:.2%}<extra></extra>"
            )
        )

        st.plotly_chart(
            figura,
            use_container_width=True
        )

        st.dataframe(
            tabla_probabilidades[["Desempeño", "Porcentaje"]],
            hide_index=True,
            use_container_width=True
        )

    except Exception as error:
        st.error("No fue posible realizar la predicción individual.")
        st.exception(error)


# ==========================================
# PREDICCIÓN MASIVA
# ==========================================

st.divider()

st.header("📂 Predicción masiva de estudiantes")

st.write(
    "Carga un archivo Excel o CSV. El sistema identificará "
    "las variables necesarias, organizará los datos y "
    "generará las predicciones de desempeño académico."
)


# ==========================================
# NORMALIZACIÓN DE ENCABEZADOS
# ==========================================

def normalizar_nombre(nombre):

    nombre = str(nombre).strip().lower()

    nombre = unicodedata.normalize("NFKD", nombre)

    nombre = "".join(
        caracter
        for caracter in nombre
        if not unicodedata.combining(caracter)
    )

    return re.sub(r"[^a-z0-9]", "", nombre)


# ==========================================
# EQUIVALENCIAS DE COLUMNAS
# ==========================================

ALIAS_COLUMNAS = {
    "fami_cuartoshogar": [
        "familia_cuartoshogar",
        "fami_cuartoshogar"
    ],

    "fami_educacionmadre": [
        "familia_educacionmadre",
        "fami_educacionmadre"
    ],

    "fami_educacionpadre": [
        "familia_educacionpadre",
        "fami_educacionpadre"
    ],

    "fami_estratovivienda": [
        "familia_estratovivienda",
        "fami_estratovivienda"
    ],

    "fami_personashogar": [
        "familia_personashogar",
        "fami_personashogar"
    ],

    "fami_tieneautomovil": [
        "familia_tiene_automovil",
        "familia_tieneautomovil",
        "familia tiene automóvil",
        "fami_tieneautomovil"
    ],

    "fami_tienecomputador": [
        "familia_tienecomputador",
        "fami_tienecomputador"
    ],

    "fami_tieneinternet": [
        "familia_tieneinternet",
        "fami_tieneinternet"
    ],

    "fami_tienelavadora": [
        "familia_tienelavadora",
        "fami_tienelavadora"
    ],

    "anio": [
        "periodo",
        "año",
        "anio"
    ],

    "edad_modelo": [
        "edad_modelo"
    ]
}


MAPA_COLUMNAS = {}

for destino, alias in ALIAS_COLUMNAS.items():

    for nombre in alias:
        MAPA_COLUMNAS[normalizar_nombre(nombre)] = destino


for columna in columnas_entrada:

    MAPA_COLUMNAS.setdefault(
        normalizar_nombre(columna),
        columna
    )


# ==========================================
# CARGA DEL ARCHIVO
# ==========================================

archivo = st.file_uploader(
    "Selecciona tu archivo Saber 11",
    type=["xlsx", "csv"],
    key="archivo_masivo"
)


if archivo is not None:

    try:

        # Leer archivo
        if archivo.name.lower().endswith(".csv"):

            listado = pd.read_csv(archivo)

        else:

            listado = pd.read_excel(archivo)

        st.success(
            f"Archivo cargado: {len(listado):,} registros."
        )

        listado.columns = [
            str(columna).strip()
            for columna in listado.columns
        ]

        # Identificar columnas
        columnas_encontradas = {}

        for columna_original in listado.columns:

            nombre_normalizado = normalizar_nombre(
                columna_original
            )

            destino = MAPA_COLUMNAS.get(
                nombre_normalizado
            )

            if destino is not None:

                columnas_encontradas.setdefault(
                    destino, []
                ).append(columna_original)

        # Detectar columnas duplicadas
        duplicadas = {
            destino: nombres
            for destino, nombres in columnas_encontradas.items()
            if len(nombres) > 1
        }

        if duplicadas:

            st.error(
                "El archivo contiene varias columnas "
                "que corresponden a una misma variable."
            )

            st.write(duplicadas)

        else:

            variables_directas = [
                columna
                for columna in columnas_entrada
                if columna not in ["anio", "edad_modelo"]
            ]

            columnas_requeridas = variables_directas + ["anio"]

            faltantes = [
                columna
                for columna in columnas_requeridas
                if columna not in columnas_encontradas
            ]

            columnas_normalizadas = {
                normalizar_nombre(columna)
                for columna in listado.columns
            }

            tiene_fecha = (
                "estufechanacimiento" in columnas_normalizadas
            )

            if (
                "edad_modelo" not in columnas_encontradas
                and not tiene_fecha
            ):
                faltantes.append(
                    "edad_modelo o estu_fechanacimiento"
                )

            if faltantes:

                st.error(
                    "No se encontraron todas las variables "
                    "necesarias para las predicciones."
                )

                st.write("Variables faltantes:", faltantes)

                st.write(
                    "Encabezados disponibles:",
                    list(listado.columns)
                )

            else:

                datos_trabajo = listado.copy()

                # Recuperar año de presentación
                columna_anio = columnas_encontradas["anio"][0]

                periodo = datos_trabajo[columna_anio]

                anio_extraido = (
                    periodo.astype("string")
                    .str.extract(r"(\d{4})", expand=False)
                )

                datos_trabajo["anio"] = pd.to_numeric(
                    anio_extraido,
                    errors="coerce"
                )

                # Calcular edad si no viene directamente
                if "edad_modelo" in columnas_encontradas:

                    columna_edad = (
                        columnas_encontradas["edad_modelo"][0]
                    )

                    datos_trabajo["edad_modelo"] = pd.to_numeric(
                        datos_trabajo[columna_edad],
                        errors="coerce"
                    )

                else:

                    columna_fecha = next(
                        columna
                        for columna in listado.columns
                        if normalizar_nombre(columna)
                        == "estufechanacimiento"
                    )

                    fechas_nacimiento = pd.to_datetime(
                        datos_trabajo[columna_fecha],
                        dayfirst=True,
                        errors="coerce"
                    )

                    edad_calculada = (
                        datos_trabajo["anio"]
                        - fechas_nacimiento.dt.year
                    )

                    datos_trabajo["edad_modelo"] = (
                        edad_calculada.where(
                            edad_calculada.between(10, 74)
                        )
                    )

                # Organizar las variables originales
                for columna in variables_directas:

                    columna_origen = (
                        columnas_encontradas[columna][0]
                    )

                    datos_trabajo[columna] = (
                        datos_trabajo[columna_origen]
                    )

                # Validar año
                rango_anio = RANGOS_NUMERICOS["anio"]

                mascara_anio = (
                    datos_trabajo["anio"].between(
                        rango_anio["min"],
                        rango_anio["max"]
                    )
                )

                datos_validos = datos_trabajo.loc[
                    mascara_anio
                ].copy()

                datos_excluidos = datos_trabajo.loc[
                    ~mascara_anio
                ].copy()

                st.info(
                    f"Registros dentro del periodo "
                    f"{rango_anio['min']}-{rango_anio['max']}: "
                    f"{len(datos_validos):,}"
                )

                if not datos_excluidos.empty:

                    st.warning(
                        f"{len(datos_excluidos):,} registros "
                        "no se procesarán por estar fuera del "
                        "periodo admitido."
                    )

                if datos_validos.empty:

                    st.error(
                        "No hay registros dentro del periodo "
                        "admitido por el modelo."
                    )

                else:

                    # Seleccionar las 18 variables
                    datos_modelo = datos_validos[
                        columnas_entrada
                    ].copy()

                    # Limpiar espacios de texto
                    for columna in CATEGORIAS:

                        datos_modelo[columna] = (
                            datos_modelo[columna].apply(
                                lambda valor:
                                valor.strip()
                                if isinstance(valor, str)
                                else valor
                            )
                        )

                    # Validar categorías
                    errores_categorias = []

                    for columna, categorias in CATEGORIAS.items():

                        valores = (
                            datos_modelo[columna].dropna()
                        )

                        desconocidos = sorted(
                            set(valores.unique()) - set(categorias)
                        )

                        if desconocidos:

                            errores_categorias.append({
                                "Variable": columna,
                                "Valores no reconocidos": str(
                                    desconocidos[:10]
                                )
                            })

                    if errores_categorias:

                        st.error(
                            "Hay categorías que no coinciden "
                            "con las utilizadas durante el entrenamiento."
                        )

                        st.dataframe(
                            pd.DataFrame(errores_categorias),
                            use_container_width=True
                        )

                    else:

                        # Ejecutar predicciones
                        with st.spinner(
                            "XGBoost está procesando los estudiantes..."
                        ):

                            predicciones, probabilidades = (
                                ejecutar_prediccion(datos_modelo)
                            )

                            resultados = datos_validos.copy()

                            resultados["Desempeno_estimado"] = (
                                predicciones
                            )

                            for clase in clases:

                                resultados[
                                    f"Probabilidad_{clase}"
                                ] = (
                                    probabilidades[clase].values * 100
                                ).round(2)

                        # Resultados
                        st.success(
                            f"Predicción completada: "
                            f"{len(resultados):,} estudiantes."
                        )

                        st.subheader(
                            "Resultados de las predicciones"
                        )

                        st.dataframe(
                            resultados.head(20),
                            use_container_width=True
                        )

                        # Distribución
                        st.subheader(
                            "Distribución del desempeño estimado"
                        )

                        distribucion = (
                            resultados["Desempeno_estimado"]
                            .value_counts()
                            .reindex(clases, fill_value=0)
                        )

                        tabla_distribucion = (
                            distribucion
                            .rename_axis("Desempeño")
                            .reset_index(name="Cantidad")
                        )

                        tabla_distribucion["Porcentaje"] = (
                            tabla_distribucion["Cantidad"]
                            / tabla_distribucion["Cantidad"].sum()
                            * 100
                        ).round(2)

                        figura_distribucion = px.pie(
                            tabla_distribucion,
                            names="Desempeño",
                            values="Cantidad",
                            color="Desempeño",
                            color_discrete_map=COLORES_DESEMPENO,
                            hole=0.45,
                            title=(
                                "Distribución del desempeño "
                                "académico estimado"
                            )
                        )

                        figura_distribucion.update_traces(
                            textinfo="label+percent",
                            hovertemplate=(
                                "<b>%{label}</b><br>"
                                "Estudiantes: %{value}<br>"
                                "Porcentaje: %{percent}<extra></extra>"
                            )
                        )

                        figura_distribucion.update_layout(
                            template="plotly_white",
                            height=450
                        )

                        st.plotly_chart(
                            figura_distribucion,
                            use_container_width=True
                        )

                        st.dataframe(
                            tabla_distribucion,
                            hide_index=True,
                            use_container_width=True
                        )

                        # Exportar Excel
                        buffer_excel = BytesIO()

                        with pd.ExcelWriter(
                            buffer_excel,
                            engine="openpyxl"
                        ) as escritor:

                            resultados.to_excel(
                                escritor,
                                sheet_name="Predicciones",
                                index=False
                            )

                            if not datos_excluidos.empty:

                                datos_excluidos.to_excel(
                                    escritor,
                                    sheet_name="No procesados",
                                    index=False
                                )

                        st.download_button(
                            label="📥 Descargar resultados en Excel",
                            data=buffer_excel.getvalue(),
                            file_name=(
                                "resultados_prediccion_saber11.xlsx"
                            ),
                            mime=(
                                "application/vnd.openxmlformats-officedocument."
                                "spreadsheetml.sheet"
                            )
                        )

    except Exception as error:

        st.error(
            f"No fue posible procesar el archivo: {error}"
        )

        st.exception(error)


# ==========================================
# PIE DE PÁGINA
# ==========================================

st.divider()

st.caption(
    "Proyecto académico | Análisis de desempeño Saber 11 | Meta"
)
