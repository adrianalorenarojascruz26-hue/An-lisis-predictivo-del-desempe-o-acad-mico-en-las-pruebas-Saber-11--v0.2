from importlib import import_module
# Se carga de forma dinámica para que el editor no marque el paquete externo como una
# importación directa no resuelta. Streamlit debe estar instalado en el entorno activo.
st = import_module("streamlit")
# Se carga dinámicamente para evitar que el editor marque como no resuelto
# el paquete externo si no está configurado en el entorno seleccionado.
joblib = import_module("joblib")
# Se carga dinámicamente para evitar que el editor marque como no resuelto
# el paquete externo si no está configurado en el entorno seleccionado.
pd = import_module("pandas")
import base64
from pathlib import Path
from io import BytesIO
import re
import unicodedata
# Se carga dinámicamente para evitar que el editor marque como no resuelto
# el paquete externo si no está configurado en el entorno seleccionado.
px = import_module("plotly.express")
# Se carga dinámicamente para evitar que el editor marque como no resuelto
# el módulo local si no lo reconoce como parte del entorno activo.
configuracion = import_module("configuracion")
CATEGORIAS = configuracion.CATEGORIAS
RANGOS_NUMERICOS = configuracion.RANGOS_NUMERICOS
COLUMNAS_ENTRADA = configuracion.COLUMNAS_ENTRADA

# Colores compartidos por las gráficas individuales y masivas
colores_desempeno = {
    "Alto": "#16A34A",
    "Medio": "#EAB308",
    "Bajo": "#DC2626"
}
# ==========================================
# CONFIGURACIÓN GENERAL
# ==========================================

st.set_page_config(
    page_title="Dashboard Predictivo Híbrido",
    page_icon="🎓",
    layout="wide"
)



# ==========================================
# FONDO PROFESIONAL Y LEGIBLE
# ==========================================

st.markdown(
    """
    <style>

    /* ==========================================
       1. FONDO GENERAL Y PANEL LATERAL
    ========================================== */

    .stApp {
        background: #F3F6FA;
    }

    [data-testid="stSidebar"] {
        background: #E8F0F8;
    }

    [data-testid="stHeader"] {
        background: #F3F6FA;
    }


    /* ==========================================
       2. TARJETAS Y CONTENEDORES
    ========================================== */

    [data-testid="stMetric"],
    div[data-testid="stExpander"],
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFA !important;
        border-radius: 12px;
        padding: 10px;
    }


    /* ==========================================
       3. TEXTOS Y TÍTULOS
    ========================================== */

    .stApp,
    .stApp p,
    .stApp label {
        color: #1F2937;
    }

    h1, h2, h3 {
        color: #17365D !important;
    }


   
/* ==========================================
   4. MENSAJES INFORMATIVOS Y DE ÉXITO
   CORRECCIÓN DE CONTRASTE
========================================== */

/* Mensajes informativos */
[data-testid="stAlert"],
[data-testid="stAlert"] > div {
    background-color: #E8F1FB !important;
    background: #E8F1FB !important;
    border: 1px solid #B7CDE5 !important;
    border-radius: 10px !important;
    box-shadow: none !important;
}

/* Todo el texto de los mensajes */
[data-testid="stAlert"] *,
[data-testid="stAlert"] p,
[data-testid="stAlert"] span {
    color: #17365D !important;
    opacity: 1 !important;
    font-weight: 600 !important;
}

/* Mensajes de éxito */
[data-testid="stAlert"][kind="success"],
[data-testid="stAlert"][kind="success"] > div {
    background: #E5F5E9 !important;
    background-color: #E5F5E9 !important;
    border-color: #A5D6B0 !important;
}

/* Texto de éxito */
[data-testid="stAlert"][kind="success"] *,
[data-testid="stAlert"][kind="success"] p,
[data-testid="stAlert"][kind="success"] span {
    color: #14532D !important;
    opacity: 1 !important;
}


    /* ==========================================
       5. CAMPOS DE SELECCIÓN DEL MENÚ LATERAL
    ========================================== */

    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        border: 1px solid #B7CDE5 !important;
        border-radius: 8px;
    }

    [data-testid="stSidebar"] [data-baseweb="select"] * {
        color: #17365D !important;
    }


    /* ==========================================
       6. CARGADOR DE ARCHIVOS EXCEL Y CSV
    ========================================== */

       /* ==========================================
       6. CARGADOR DE ARCHIVOS EXCEL Y CSV
    ========================================== */

    /* Área de carga */
    [data-testid="stFileUploader"] section {
        background-color: #FFFFFF !important;
        border: 1px dashed #7895B5 !important;
        border-radius: 10px !important;
    }

    /* Texto del cargador */
    [data-testid="stFileUploader"] * {
        color: #17365D !important;
    }

    /* Botón para seleccionar archivo */
    [data-testid="stFileUploader"] button {
        background-color: #E8F1FB !important;
        color: #17365D !important;
        border: 1px solid #7895B5 !important;
        border-radius: 8px !important;
    }

    /* Texto e iconos del botón */
    [data-testid="stFileUploader"] button * {
        color: #17365D !important;
        fill: #17365D !important;
    }

    /* Efecto al pasar el cursor */
    [data-testid="stFileUploader"] button:hover {
        background-color: #D5E6F7 !important;
        border-color: #24558A !important;
    }

    /* ==========================================
       7. BOTONES GENERALES
    ========================================== */

    .stButton > button {
        background-color: #17365D !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 8px !important;
    }

    .stButton > button:hover {
        background-color: #24558A !important;
        color: #FFFFFF !important;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==========================================
# CARGA DEL MODELO
# ==========================================

RUTA_MODELO = (
    Path(__file__).parent
    / "artefactos_dashboard"
    / "modelo_predictivo_xgboost.joblib"
)

@st.cache_resource
def cargar_modelo():
    return joblib.load(RUTA_MODELO)

try:
    artefactos = cargar_modelo()

    modelo = artefactos["modelo"]
    codificador = artefactos["codificador"]
    columnas_entrada = artefactos["columnas_entrada"]
    clases = artefactos["clases"]

except Exception as error:
    st.error(f"No fue posible cargar el modelo: {error}")
    st.stop()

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

st.success("Modelo XGBoost cargado correctamente.")

st.divider()

# ==========================================
# FORMULARIO DE PREDICCIÓN INDIVIDUAL
# ==========================================

st.sidebar.header("🎓 Predicción individual")

with st.sidebar.form("formulario_prediccion"):

    st.subheader("Información del estudiante")

    datos_estudiante = {}

    for columna in columnas_entrada:

        if columna in CATEGORIAS:

            datos_estudiante[columna] = st.selectbox(
                columna.replace("_", " ").capitalize(),
                options=CATEGORIAS[columna]
            )

        elif columna in RANGOS_NUMERICOS:

            rango = RANGOS_NUMERICOS[columna]

            valor = st.number_input(
                columna.replace("_", " ").capitalize(),
                min_value=float(rango["min"]),
                max_value=float(rango["max"]),
                value=float(rango["default"]),
                step=1.0
            )

            if columna == "anio":
                valor = int(valor)

            datos_estudiante[columna] = valor

    ejecutar_prediccion = st.form_submit_button(
        "🔍 Predecir desempeño"
    )
    # ==========================================
# RESULTADO DE LA PREDICCIÓN
# ==========================================

if ejecutar_prediccion:

    datos = pd.DataFrame(
        [datos_estudiante],
        columns=columnas_entrada
    )

    prediccion_codificada = modelo.predict(datos)

    resultado = codificador.inverse_transform(
        prediccion_codificada
    )

    st.header("Resultado de la predicción")

    st.success(
        f"Desempeño académico estimado: **{resultado[0]}**"
    )

    if hasattr(modelo, "predict_proba"):

        probabilidades = modelo.predict_proba(datos)[0]

        tabla_probabilidades = pd.DataFrame({
            "Desempeño": codificador.classes_,
            "Probabilidad": probabilidades
        })

        st.subheader("Probabilidad estimada por clase")

        tabla_probabilidades["Porcentaje"] = (
            tabla_probabilidades["Probabilidad"] * 100
        ).round(2)

        # Gráfica interactiva de probabilidades
        fig_probabilidades = px.bar(
            tabla_probabilidades,
            x="Desempeño",
            y="Probabilidad",
            color="Desempeño",
            color_discrete_map=colores_desempeno,
            text=tabla_probabilidades["Porcentaje"].apply(
                lambda x: f"{x:.2f}%"
            ),
            title="Probabilidad estimada por nivel de desempeño"
        )

        fig_probabilidades.update_layout(
            template="plotly_white",
            xaxis_title="Nivel de desempeño",
            yaxis_title="Probabilidad",
            yaxis_tickformat=".0%",
            showlegend=False,
            height=400
        )

        fig_probabilidades.update_traces(
            textposition="outside",
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Probabilidad: %{y:.2%}<extra></extra>"
            )
        )

        st.plotly_chart(
            fig_probabilidades,
            use_container_width=True
        )

        st.dataframe(
            tabla_probabilidades[
                ["Desempeño", "Porcentaje"]
            ],
            hide_index=True,
            use_container_width=True
        )
        # ==========================================
# MÓDULO DE PREDICCIÓN MASIVA AUTOMÁTICA
# ==========================================

st.divider()
st.header("📂 Predicción masiva de estudiantes")

st.write(
    "Carga tu archivo Excel o CSV. El sistema identificará "
    "automáticamente las variables necesarias para el modelo, "
    "ignorará las columnas adicionales y generará las predicciones."
)


# Normalizar encabezados para reconocer diferencias
def normalizar_nombre(nombre):
    nombre = str(nombre).strip().lower()

    nombre = unicodedata.normalize("NFKD", nombre)
    nombre = "".join(
        caracter for caracter in nombre
        if not unicodedata.combining(caracter)
    )

    return re.sub(r"[^a-z0-9]", "", nombre)


# Equivalencias entre los encabezados del archivo
# y las variables utilizadas por el modelo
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
archivo = st.file_uploader(
    "Selecciona el archivo",
    type=["csv", "xlsx", "xls"]
)

if archivo is not None:

    try:

        # 1. Leer el archivo cargado
        if archivo.name.lower().endswith(".csv"):
            listado = pd.read_csv(archivo)
        else:
            listado = pd.read_excel(archivo)

        if listado.empty:
            st.warning("El archivo cargado no contiene registros.")

        else:

            datos_trabajo = listado.copy()

            # Mapa de encabezados normalizados encontrados
            encabezados_normalizados = {
                normalizar_nombre(columna): columna
                for columna in listado.columns
            }

            columnas_encontradas = {}
            columnas_faltantes = []

            # 2. Buscar cada variable de entrada en el archivo
            for columna_modelo in columnas_entrada:

                nombres_posibles = (
                    ALIAS_COLUMNAS[columna_modelo]
                    if columna_modelo in ALIAS_COLUMNAS
                    else [columna_modelo]
                )

                columna_encontrada = next(
                    (
                        encabezados_normalizados[nombre_normalizado]
                        for nombre in nombres_posibles
                        for nombre_normalizado in [
                            normalizar_nombre(nombre)
                        ]
                        if nombre_normalizado
                        in encabezados_normalizados
                    ),
                    None
                )

                if columna_encontrada is not None:
                    columnas_encontradas[columna_modelo] = [
                        columna_encontrada
                    ]
                elif columna_modelo not in (
                    "edad_modelo",
                    "anio"
                ):
                    columnas_faltantes.append(columna_modelo)

            # Edad: aceptar edad directa o calcularla desde nacimiento
            if "edad_modelo" in columnas_entrada:

                if "edad_modelo" in columnas_encontradas:

                    columna_edad = columnas_encontradas[
                        "edad_modelo"
                    ][0]

                    datos_trabajo["edad_modelo"] = pd.to_numeric(
                        datos_trabajo[columna_edad],
                        errors="coerce"
                    )

                else:

                    nombres_edad = [
                        "estu_fechanacimiento",
                        "estu_fecha_nacimiento",
                        "estufechanacimiento"
                    ]

                    columna_fecha = next(
                        (
                            encabezados_normalizados[
                                normalizar_nombre(nombre)
                            ]
                            for nombre in nombres_edad
                            if normalizar_nombre(nombre)
                            in encabezados_normalizados
                        ),
                        None
                    )

                    if columna_fecha is None:
                        columnas_faltantes.append("edad_modelo")
                        datos_trabajo["edad_modelo"] = pd.NA

                    else:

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

            # Año: buscarlo mediante alias
            if "anio" in columnas_entrada:

                if "anio" not in columnas_encontradas:

                    columnas_faltantes.append("anio")

                else:

                    columna_anio = columnas_encontradas["anio"][0]
                    datos_trabajo["anio"] = pd.to_numeric(
                        datos_trabajo[columna_anio],
                        errors="coerce"
                    )

            if columnas_faltantes:

                st.error(
                    "Faltan las siguientes variables requeridas: "
                    + ", ".join(sorted(set(columnas_faltantes)))
                )

            else:

                variables_directas = [
                    columna
                    for columna in columnas_entrada
                    if columna not in (
                        "edad_modelo",
                        "anio"
                    )
                ]

                # 6. Crear las variables con los nombres del modelo
                for columna in variables_directas:

                    columna_origen = (
                        columnas_encontradas[columna][0]
                    )

                    datos_trabajo[columna] = (
                        datos_trabajo[columna_origen]
                    )

                # 7. Validar el año admitido por el modelo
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

                if len(datos_excluidos) > 0:
                    st.warning(
                        f"{len(datos_excluidos):,} registros "
                        "no se procesarán por tener un año "
                        "fuera del periodo admitido."
                    )

                if datos_validos.empty:

                    st.error(
                        "No hay registros dentro del periodo "
                        "admitido por el modelo."
                    )

                else:

                    # 8. Seleccionar exclusivamente las 18 variables
                    datos_modelo = datos_validos[
                        columnas_entrada
                    ].copy()

                    # Limpiar espacios de variables categóricas
                    for columna in CATEGORIAS:

                        datos_modelo[columna] = (
                            datos_modelo[columna].apply(
                                lambda valor:
                                valor.strip()
                                if isinstance(valor, str)
                                else valor
                            )
                        )

                    # 9. Validar categorías admitidas por el modelo
                    errores_categorias = []

                    for columna in CATEGORIAS:

                        categorias_admitidas = CATEGORIAS[columna]
                        valores_incorrectos = sorted(
                            datos_modelo[columna][
                                ~datos_modelo[columna].isin(
                                    categorias_admitidas
                                )
                            ].dropna().unique().tolist(),
                            key=str
                        )

                        if valores_incorrectos:
                            errores_categorias.append({
                                "Variable": columna,
                                "Valores no admitidos": ", ".join(
                                    map(str, valores_incorrectos)
                                )
                            })

                    if errores_categorias:

                        st.warning(
                            "Hay categorías que no coinciden "
                            "con las utilizadas durante el "
                            "entrenamiento del modelo."
                        )

                        st.dataframe(
                            pd.DataFrame(errores_categorias),
                            use_container_width=True
                        )

                    else:

                        # 10. Ejecutar predicciones
                        with st.spinner(
                            "XGBoost está procesando los estudiantes..."
                        ):

                            predicciones_codificadas = (
                                modelo.predict(datos_modelo)
                            )

                            predicciones = (
                                codificador.inverse_transform(
                                    predicciones_codificadas
                                )
                            )

                            resultados = datos_validos.copy()

                            resultados[
                                "Desempeno_estimado"
                            ] = predicciones

                            # Calcular probabilidades
                            if hasattr(modelo, "predict_proba"):

                                probabilidades = (
                                    modelo.predict_proba(
                                        datos_modelo
                                    )
                                )

                                for i, clase in enumerate(
                                    codificador.classes_
                                ):

                                    resultados[
                                        f"Probabilidad_{clase}"
                                    ] = (
                                        probabilidades[:, i] * 100
                                    ).round(2)

                        # 11. Presentar resultados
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

                        # Distribución del desempeño
                        st.subheader(
                            "Distribución del desempeño estimado"
                        )

                        distribucion = (
                            resultados["Desempeno_estimado"]
                            .value_counts()
                            .reindex(
                                codificador.classes_,
                                fill_value=0
                            )
                        )
                        # Gráfica interactiva de distribución masiva
                        tabla_distribucion = distribucion.rename_axis(
                            "Desempeño"
                        ).reset_index(name="Cantidad")

                        tabla_distribucion["Porcentaje"] = (
                            tabla_distribucion["Cantidad"]
                            / tabla_distribucion["Cantidad"].sum()
                            * 100
                        ).round(2)

                        fig_distribucion = px.pie(
                            tabla_distribucion,
                            names="Desempeño",
                            values="Cantidad",
                            color="Desempeño",
                            color_discrete_map=colores_desempeno,
                            hole=0.45,
                            title="Distribución del desempeño académico estimado"
                        )

                        fig_distribucion.update_traces(
                            textinfo="label+percent",
                            hovertemplate=(
                                "<b>%{label}</b><br>"
                                "Estudiantes: %{value}<br>"
                                "Porcentaje: %{percent}<extra></extra>"
                            )
                        )

                        fig_distribucion.update_layout(
                            template="plotly_white",
                            height=450
                        )

                        st.plotly_chart(
                            fig_distribucion,
                            use_container_width=True
                        )

                        # 12. Generar Excel descargable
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
# ==========================================
# PIE DE PÁGINA
# ==========================================

st.divider()

st.caption(
    "Proyecto académico | Análisis de desempeño Saber 11 | Meta"
)