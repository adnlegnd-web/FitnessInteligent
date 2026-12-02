import copy
import random
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent

# ==============================================================================
# Importacion de catálogos internos y validación de columnas
# ==============================================================================

# Semilla fija para garantizar repetibilidad en auditoría y pruebas
SEMILLA_GLOBAL = 42
# Macros = proteina, grasa y carbohidratos

COLUMNAS_ALIMENTOS = {
    "ID", "Nombre del Alimento", "Categoría", "Calorías (kcal)", "Proteína (g)",
    "Grasa (g)", "Carbohidratos (g)", "Fibra (g)", "Sodio (mg)", "Azúcar (g)",
    "Alergias", "Apto Vegano", "Apto Vegetariano", "Apto Pescatariano",
    "Porción Mínima (g)", "Porción Máxima (g)", "Porción Recomendada (g)",
    "Estado de Preparación", "Tiempos de Comida", "Fuente"
}

COLUMNAS_EJERCICIOS = {
    "ID", "Nombre del Ejercicio", "Grupo Muscular / Patrón", "Músculo Principal",
    "Músculos Secundarios", "Patrón de Movimiento", "Nivel", "Equipo Requerido",
    "MET", "Series Recomendadas", "Repeticiones Min", "Repeticiones Max",
    "Descanso (seg)", "Restricciones", "Alternativa Segura", "Fuente"
}


@st.cache_data
def cargar_csv_interno(nombre_archivo, columnas_requeridas):
    """
    Carga exclusivamente los catálogos internos validados desde la carpeta /data
    y verifica la integridad de sus columnas antes de devolver el DataFrame.
    """
    ruta_local = BASE_DIR / "data" / nombre_archivo
    if not ruta_local.exists():
        raise FileNotFoundError(f"No se encontró el catálogo interno: {ruta_local}")

    df = pd.read_csv(ruta_local)
    faltantes = columnas_requeridas - set(df.columns)
    if faltantes:
        raise ValueError(
            f"El catálogo '{nombre_archivo}' no tiene el formato esperado. "
            f"Columnas faltantes: {', '.join(sorted(faltantes))}"
        )
    return df


def normalizar_texto(texto):
    """Elimina acentos, convierte a minúsculas y limpia espacios."""
    if pd.isna(texto) or not texto: #si el texto es NaN  o None retorna "" y evita romperse
        return ""
    texto_str = str(texto).strip().lower() # Elimina espacios sobrantes al inicio/final y pasa todo a minúsculas.
    return "".join(c for c in unicodedata.normalize("NFD", texto_str) if unicodedata.category(c) != "Mn")
    # quita acentos

# DICCIONARIO SIMÉTRICO DE ALÉRGENOS, DERIVADOS Y SINÓNIMOS
SINONIMOS_GLUTEN_TRIGO = {
    "gluten", "trigo", "avena", "cebada", "centeno",
    "harina", "harina de trigo", "pan", "pasta", "semola", "celiaco"
}
MAPA_SINONIMOS_ALERGENOS = {
    "lacteos": {"lacteos", "lacteo", "leche", "lactosa", "suero", "whey", "caseina", "queso", "yogur", "mantequilla", "crema"},
    "gluten": SINONIMOS_GLUTEN_TRIGO,
    "trigo": SINONIMOS_GLUTEN_TRIGO,
    "huevo": {"huevo", "huevos", "clara", "claras", "yema", "albumina", "ovoalbumina", "mayonesa"},
    "soya": {"soya", "soja", "tofu", "tempeh", "edamame", "lecitina de soya", "proteina de soya"},
    "cacahuate": {"cacahuate", "cacahuates", "mani", "crema de cacahuate", "mantequilla de mani"},
    "frutos secos": {"frutos secos", "almendra", "almendras", "nuez", "nueces", "pistache", "pistaches", "avellana", "castana"},
    "pescado": {"pescado", "salmon", "atun", "tilapia", "bacalao", "trucha", "sardina"},
    "mariscos": {"mariscos", "crustaceos", "camaron", "camarones", "langosta", "cangrejo", "moluscos", "pulpo", "ostion"},
    "sesamo": {"sesamo", "ajonjoli", "tahini", "pasta de sesamo", "aceite de sesamo"}
}

CATEGORIAS_PERMITIDAS = {
    "proteina", "carbohidrato", "leguminosa", "fruta",
    "vegetal", "lacteo", "grasa", "postre"
}


def procesar_catalogos(df_alim, df_ejer):
    """
    Transforma y valida los DataFrames de alimentos y ejercicios en
    estructuras normalizadas listas para los motores de inferencia y optimización.
    """
    try:
        catalogo_alimentos = []
         # Por cada alimento realiza cinco transformaciones y descarta cualquier fila que no tenga nombre de alimento
        for _, row in df_alim.dropna(subset=["Nombre del Alimento"]).iterrows(): 
            # Normalización de alérgenos declarados y expansión a sus derivados
            alergias_raw = normalizar_texto(row["Alergias"])
            alergias_base = (
                set() if alergias_raw in ["ninguno", "nan", ""]
                else {a.strip() for a in alergias_raw.split(",")}
            )
            # si algún alérgeno existe en MAPA_SINONIMOS_ALERGENOS, añade todos sus derivados a alergenos_expandidos
            alergenos_expandidos = set(alergias_base)
            for al_item in alergias_base:
                if al_item in MAPA_SINONIMOS_ALERGENOS:
                    alergenos_expandidos.update(MAPA_SINONIMOS_ALERGENOS[al_item])
            # Tokenización de palabras completas del nombre para alergias adicionales seguras (evita 'sal' -> 'salmon')
            palabras_nombre = set(re.findall(r"\w+", normalizar_texto(row["Nombre del Alimento"]))) # Extrae cada palabra individual del nombre del alimento
            categoria_norm = normalizar_texto(row["Categoría"])
            if categoria_norm not in CATEGORIAS_PERMITIDAS:
                raise ValueError(f"Categoría '{categoria_norm}' no reconocida en {row['Nombre del Alimento']}") # Verifica que la categoría normalizada pertenezca a CATEGORIAS_PERMITIDAS
            # Clasificación de azúcar: intrínseco (fruta/lácteo natural/vegetal) vs libre/añadido
            # clasifica como azúcar libre/añadido únicamente a los postres, la miel y los lácteos con fruta añadida (como el yogur con fruta)
            azucar_total = float(row["Azúcar (g)"])
            es_azucar_libre = (
                categoria_norm == "postre"
                or "miel" in palabras_nombre
                or ("fruta" in palabras_nombre and categoria_norm == "lacteo")
            )

            alimento = {
                "id": str(row["ID"]).strip(),
                "nombre": str(row["Nombre del Alimento"]).strip(),
                "palabras_clave": palabras_nombre | alergenos_expandidos, # une ambos conjuntos para buscar mas facil, nombre, alorgenos declarados y derivados.
                "categoria": categoria_norm, # Siempre sin acentos: 'proteina', 'lacteo', 'vegetal', etc.
                "calorias": float(row["Calorías (kcal)"]),
                "proteina": float(row["Proteína (g)"]),
                "grasa": float(row["Grasa (g)"]),
                "carbs": float(row["Carbohidratos (g)"]),
                "fibra": float(row["Fibra (g)"]),
                "sodio": float(row["Sodio (mg)"]),
                "azucar_total": azucar_total,
                "azucar_libre": azucar_total if es_azucar_libre else 0.0,
                "alergias": alergenos_expandidos,
                "apto_vegano": normalizar_texto(row["Apto Vegano"]),
                "apto_vegetariano": normalizar_texto(row["Apto Vegetariano"]),
                "apto_pescatariano": normalizar_texto(row["Apto Pescatariano"]),
                "porcion_min_g": float(row["Porción Mínima (g)"]),
                "porcion_max_g": float(row["Porción Máxima (g)"]),
                "porcion_rec_g": float(row["Porción Recomendada (g)"]),
                "estado": str(row["Estado de Preparación"]).strip(),
                "tiempos_comida": [normalizar_texto(t) for t in str(row["Tiempos de Comida"]).split(",")],
                "fuente": str(row["Fuente"]).strip()
            }
            catalogo_alimentos.append(alimento)

        catalogo_ejercicios = {}
        for _, row in df_ejer.dropna(subset=["Nombre del Ejercicio"]).iterrows(): # checar que la fila nombre siempre tenga un nombre de ejercicio.
            grupo_clave = normalizar_texto(row["Grupo Muscular / Patrón"]).replace(" ", "_") # normaliza el texto a "Sentadilla y Cuádriceps" a "sentadilla_y_cuadriceps"
            restricciones_raw = normalizar_texto(row["Restricciones"])
            restricciones_set = (set() if restricciones_raw in ["ninguna", "nan", ""]else {r.strip() for r in restricciones_raw.split(",")})
            # Convierte la columna Restricciones en un conjunto (restricciones_set)
            # para que el motor biomecánico cruce las lesiones del usuario con .isdisjoint()
            ejercicio = {
                "id": str(row["ID"]).strip(),
                "nombre": str(row["Nombre del Ejercicio"]).strip(),
                "grupo_clave": grupo_clave,
                "musculo_principal": str(row["Músculo Principal"]).strip(),
                "musculos_secundarios": str(row["Músculos Secundarios"]).strip(),
                "patron": str(row["Patrón de Movimiento"]).strip(),
                "nivel": normalizar_texto(row["Nivel"]),
                "equipo": normalizar_texto(row["Equipo Requerido"]).replace(" ", "_"),
                "met": float(row["MET"]),
                "series": int(row["Series Recomendadas"]),
                "reps_min": int(row["Repeticiones Min"]),
                "reps_max": int(row["Repeticiones Max"]),
                "descanso_seg": int(row["Descanso (seg)"]),
                "restricciones": restricciones_set,
                "alternativa": str(row["Alternativa Segura"]).strip(),
                "fuente": str(row["Fuente"]).strip()
            }
            # si la clave del grupo muscular aún no existe en el diccionario, crea una lista vacía y
            # agrega el ejercicio; si ya existe, simplemente lo añade a esa lista.
            catalogo_ejercicios.setdefault(grupo_clave, []).append(ejercicio)

        return catalogo_alimentos, catalogo_ejercicios

    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"Error crítico al procesar los catálogos CSV. Verifique columnas y formato: {e}")


# ==============================================================================
# MOTOR DE INFERENCIA CLÍNICO Y NUTRICIONAL
# ==============================================================================

def ejecutar_motor_inferencia_nutricional(perfil):
    reglas_trazabilidad = []
    alertas = []
    estado = "NORMAL"

    # 0. Validación de datos biométricos
    if perfil["peso"] <= 30 or perfil["peso"] > 250 or perfil["altura"] <= 120 or perfil["altura"] > 230:
        return {
            "estado": "DERIVACION",
            "motivo": "Parámetros antropométricos fuera de rango fisiológico válido.",
            "alertas": ["ERROR DE VALIDACIÓN: Peso o altura fuera de límites biológicos admisibles."],
            "reglas": ["R-VAL-01: Rechazo por datos biométricos fuera de rango."],
            "metas": None
        }

    # 1. Validación de población objetivo Mifflin-St Jeor (19 a 78 años)
    if perfil["edad"] < 19 or perfil["edad"] > 78:
        return {
            "estado": "DERIVACION",
            "motivo": f"Edad ({perfil['edad']} años) fuera de la cohorte validada por Mifflin et al. (1990) [19–78 años].",
            "alertas": [
                f"DERIVACIÓN CLÍNICA: La ecuación de Mifflin-St Jeor se estudió en adultos de 19 a 78 años. "  # noqa: ISC004
                f"No se emiten cálculos automáticos para {perfil['edad']} años."
            ],
            "reglas": ["R-POB-01: Detención por edad fuera del rango 19-78 años (Mifflin et al., 1990)."],
            "metas": None
        }

    # 2. Condiciones clínicas diferenciadas con detención real
    condicion = perfil.get("condicion_especial", "Ninguna")
    if condicion != "Ninguna":
        protocolos_derivacion = {
            "Enfermedad Renal": "DERIVACIÓN NEFROLÓGICA: La ingesta proteica deportiva (1.4–2.0 g/kg) está contraindicada sin control de tasa de filtración glomerular.",
            "Embarazo": "DERIVACIÓN OBSTÉTRICA: El embarazo requiere ajustes energéticos trimestrales y control específico de micronutrientes.",
            "Lactancia": "DERIVACIÓN MATERNO-INFANTIL: La lactancia demanda ajustes calóricos e hídricos individualizados.",
            "Patología Metabólica / Diabetes Descontrolada": "DERIVACIÓN ENDOCRINOLÓGICA: Se requiere titulación clínica de carbohidratos y monitoreo glucémico.",
            "Lesión Aguda sin Alta Médica": "DERIVACIÓN TRAUMATOLÓGICA: No se prescriben planes de entrenamiento ante lesiones agudas sin alta profesional."
        }
        return {
            "estado": "DERIVACION",
            "motivo": f"Condición clínica prioritaria: {condicion}",
            "alertas": [protocolos_derivacion.get(condicion, "DERIVACIÓN CLÍNICA REQUERIDA.")],
            "reglas": [f"R-CLIN-01: Detención total de prescripción por condición '{condicion}'."],
            "metas": None
        }

    # --- 3. TAMIZAJE ANTROPOMÉTRICO (IMC + % GRASA OPCIONAL)  ---
    # evaluación rápida, sencilla que utiliza mediciones físicas
    # del cuerpo para detectar de manera temprana riesgos nutricionales o de salud.
    altura_m = perfil["altura"] / 100.0
    imc = perfil["peso"] / (altura_m ** 2)
    grasa_pct = perfil.get("grasa_corporal")
    objetivo = perfil["objetivo"]

    if imc < 18.5:
        """Si el objetivo es Pérdida de grasa, bloquea el déficit ("DERIVACION").
        Si no solicita déficit, marca "PRECAUCION" y sugiere seguimiento profesional.
        """
        if objetivo == "Pérdida de grasa":
            return {
                "estado": "DERIVACION",
                "motivo": f"Bajo peso (IMC {imc:.1f} kg/m²) incompatible con déficit calórico.",
                "alertas": [f"DERIVACIÓN POR RIESGO (IMC {imc:.1f}): Se bloquea la pérdida de grasa en IMC < 18.5 kg/m²."],
                "reglas": ["R-ANT-01: Bloqueo de déficit energético en bajo peso."],
                "metas": None
            }
        estado = "PRECAUCION"
        alertas.append(f"PRECAUCIÓN (IMC {imc:.1f}): Bajo peso detectado. Se sugiere supervisión profesional.")
        reglas_trazabilidad.append("R-ANT-02: Alerta de bajo peso sin solicitud de déficit.")

    elif imc >= 35.0:
        """Detiene la estimación automática ("DERIVACION"), ya que fórmulas basadas
        en peso corporal total sin evaluación de composición corporal pueden sesgar
        fuertemente el cálculo en obesidad severa.
        """
        return {
            "estado": "DERIVACION",
            "motivo": f"IMC ({imc:.1f} kg/m²) excede el límite de estimación automática basada en peso total.",
            "alertas": [
                f"REVISIÓN REQUERIDA (IMC {imc:.1f}): En IMC >= 35, calcular proteína y energía por peso total sin "  # noqa: ISC004
                "evaluación clínica de masa libre de grasa introduce sesgos severos."
            ],
            "reglas": ["R-ANT-03: Detención por IMC >= 35.0 kg/m²."],
            "metas": None
        }

    elif imc >= 30.0 and objetivo == "Aumento de masa muscular":
        """Como el IMC no distingue masa magra de tejido adiposo (OMS / ACSM),
        solo permite continuar en "PRECAUCION" si el usuario reportó un porcentaje
        de grasa atlético de referencia <= 18% en hombres o <= 25% en mujeres);
        de lo contrario, deriva a valoración.
        """
        es_musculado_verificado = (
            grasa_pct is not None and
            ((perfil["sexo"] == "Hombre" and grasa_pct <= 18.0) or (perfil["sexo"] == "Mujer" and grasa_pct <= 25.0))
        )
        if not es_musculado_verificado:
            return {
                "estado": "DERIVACION",
                "motivo": f"Solicitud de superávit energético con IMC {imc:.1f} sin composición corporal que descarte adiposidad.",
                "alertas": [
                    f"REVISIÓN ANTROPOMÉTRICA (IMC {imc:.1f}): El IMC por sí solo es insuficiente para prescribir un superávit "  # noqa: ISC004
                    "energético cuando es >= 30. Se requiere medición de % de grasa corporal o valoración presencial."
                ],
                "reglas": ["R-ANT-04: Bloqueo de superávit en IMC >= 30 sin respaldo de % de grasa corporal."],
                "metas": None
            }
        estado = "PRECAUCION"
        alertas.append(f"PRECAUCIÓN (IMC {imc:.1f} con {grasa_pct}% grasa): Superávit autorizado por baja adiposidad reportada.")

    elif imc >= 25.0 and objetivo == "Aumento de masa muscular":
        """No impone un cambio forzado de objetivo, pero activa "PRECAUCION"
        recomendando vigilar el perímetro de cintura cada dos semanas.
        """
        estado = "PRECAUCION"
        alertas.append(
            f"TAMIZAJE IMC ({imc:.1f}): Rango 25.0–29.9. Dado que el IMC no distingue músculo de grasa, "
            "monitorea el perímetro de cintura cada 2 semanas durante el superávit conservador."
        )
        reglas_trazabilidad.append("R-ANT-05: Precaución de seguimiento en IMC 25.0-29.9.")

    # --- 4. TMB Y ESTIMACIÓN DE ACTIVIDAD CON CALIBRACIÓN  ---
    # Fórmula de TMB: Ecuación de Mifflin-St Jeor (1990)
    if perfil["sexo"] == "Hombre":
        tmb = (10.0 * perfil["peso"]) + (6.25 * perfil["altura"]) - (5.0 * perfil["edad"]) + 5.0
    else:
        tmb = (10.0 * perfil["peso"]) + (6.25 * perfil["altura"]) - (5.0 * perfil["edad"]) - 161.0
    reglas_trazabilidad.append(f"R-MET-01: TMB estimada en {round(tmb)} kcal/día (Mifflin-St Jeor, 1990).")
    # Gasto Energético Total (GET) y Factor de Actividad:GET = TMB X FA
    # factores convencionales de nivel de actividad física (PAL) de los informes FAO / OMS / UNU
    factores_fa = {"Sedentario": 1.2, "Ligero": 1.375, "Moderado": 1.55, "Alto": 1.725}
    fa_base = factores_fa[perfil["actividad"]]
    min_semanales = perfil["dias_gym"] * perfil["tiempo_gym"]
    # Se evita sumar por separado las calorías del gimnasio al GET para no duplicar el gasto del ejercicio.
    # Cruce entre factor seleccionado y volumen semanal de entrenamiento declarado
    if perfil["actividad"] == "Sedentario" and min_semanales >= 180:
        fa_base = 1.375
        estado = "PRECAUCION"
        alertas.append(
            f"CALIBRACIÓN INICIAL FA: Seleccionaste 'Sedentario', pero entrenas {min_semanales} min/semana "
            f"({perfil['dias_gym']} días x {perfil['tiempo_gym']} min). Se ajustó el factor estimado de 1.20 a 1.375."
        )
        reglas_trazabilidad.append("R-MET-02: Ajuste de FA inicial por volumen de entrenamiento >= 180 min/sem.")
    elif perfil["actividad"] in ["Moderado", "Alto"] and min_semanales <= 90:
        estado = "PRECAUCION"
        alertas.append(
            f"AVISO DE ESTIMACIÓN FA: El factor '{perfil['actividad']}' ({fa_base}) es una aproximación que asume "
            f"alta movilidad cotidiana además de tus {min_semanales} min/sem de ejercicio. Ajusta según evolución real."
        )
        reglas_trazabilidad.append("R-MET-03: Alerta de posible sobreestimación de FA.")

    get_estimado = tmb * fa_base
    # NIDDK Body Weight Planner
    # Calibración empírica si el usuario cuenta con registros de 2 semanas (1 kg tejido ~= 7700 kcal -> ~550 kcal/día en 14 días)
    if perfil.get("calibracion_activa", False):
        delta_kcal_diario = (perfil["cambio_peso_2sem_kg"] * 7700.0) / 14.0
        get_empirico = perfil["ingesta_previa_kcal"] - delta_kcal_diario
        if 1000.0 <= get_empirico <= 5000.0:
            get_estimado = get_empirico
            reglas_trazabilidad.append(f"R-MET-04: GET calibrado empíricamente a {round(get_estimado)} kcal según tendencia de peso.")

     # --- 5. CÁLCULO Y VALIDACIÓN ESTRICTA DE MACRONUTRIENTES ---
    # Recomendaciones moderadas y conservadoras citadas en guías de control de peso (NIDDK)
    if objetivo == "Pérdida de grasa":
        calorias_meta = get_estimado * 0.85 # Déficit inicial moderado del 15%
        prot_kg = 1.8
        pct_grasa = 0.25
    elif objetivo == "Aumento de masa muscular":
        # ISSN (International Society of Sports Nutrition — Jäger et al., 2017),
        # que ubica el rango habitual para personas activas/entrenadas entre 1.4 y 2.0 g/kg/día.
        calorias_meta = get_estimado * 1.10 # Superávit conservador del 10%
        prot_kg = 1.6
        pct_grasa = 0.25
    else:
        calorias_meta = get_estimado
        prot_kg = 1.6
        pct_grasa = 0.28

    proteina_meta = perfil["peso"] * prot_kg
    grasa_meta = (calorias_meta * pct_grasa) / 9.0
    carbs_meta = (calorias_meta - (proteina_meta * 4.0) - (grasa_meta * 9.0)) / 4.0
    # Comprobación de carbohidratos mínimos (130 g/día RDA National Academies) SIN alterar calorias_meta
    if carbs_meta < 130.0:
        # Intentamos rebalancear dentro del límite inferior deportivo (1.4 g/kg prot y 20% grasa)
        prot_ajustada = perfil["peso"] * 1.4
        grasa_ajustada = (calorias_meta * 0.20) / 9.0
        carbs_ajustados = (calorias_meta - (prot_ajustada * 4.0) - (grasa_ajustada * 9.0)) / 4.0

        if carbs_ajustados >= 130.0:
            proteina_meta, grasa_meta, carbs_meta = prot_ajustada, grasa_ajustada, carbs_ajustados
            estado = "PRECAUCION"
            alertas.append(
                "REBALANCEO NUTRICIONAL: Para mantener exactamente tu meta calórica y asegurar >= 130 g/día de "
                "carbohidratos sin inflar las calorías totales, se ajustó la proteína a 1.4 g/kg y la grasa al 20%."
            )
            reglas_trazabilidad.append("R-NUT-01: Rebalanceo de macros conservando invariante la meta calórica.")
        else:
            return {
                "estado": "DERIVACION",
                "motivo": f"Distribución de macronutrientes incompatible con {round(calorias_meta)} kcal.",
                "alertas": [
                    f"INCOMPATIBILIDAD NUTRICIONAL: Con {round(calorias_meta)} kcal y {perfil['peso']} kg de peso, "  # noqa: ISC004
                    f"los carbohidratos residuales ({round(carbs_ajustados)} g) no alcanzan el mínimo de 130 g/día sin "
                    "romper la meta energética. Se requiere ajuste profesional de restricciones."
                ],
                "reglas": ["R-NUT-02: Detención por imposibilidad de satisfacer simultáneamente energía y macros mínimos."],
                "metas": None
            }

    reglas_trazabilidad.append(
        f"R-NUT-03: Estrategia '{objetivo}' -> {round(calorias_meta)} kcal "
        f"(P: {round(proteina_meta)}g, G: {round(grasa_meta)}g, C: {round(carbs_meta)}g)."
    )

    return {
        "estado": estado,
        "motivo": None,
        "alertas": alertas,
        "reglas": reglas_trazabilidad,
        "metas": {
            "tmb": round(tmb),
            "get_estimado": round(get_estimado),
            "calorias": round(calorias_meta),
            "proteina": round(proteina_meta),
            "grasa": round(grasa_meta),
            "carbs": round(carbs_meta),
            # regla de 14g de fibra por cada 1000kcal de las National Academies (NASEM)
            "fibra_min": round((calorias_meta / 1000.0) * 14.0),
             # límite de referencia poblacional para adultos de las Dietary Guidelines for Americans y NASEM (CDR)
            "sodio_max": 2300,
            # tope del 10% de la energía diaria proveniente de azúcares libres/añadidos
            # recomendado por la OMS y las Dietary Guidelines for Americans.
            "azucar_libre_max": round((calorias_meta * 0.10) / 4.0) # < 10% kcal en azúcares libres
        }
    }


# ==============================================================================
# MOTOR DE INFERENCIA BIOMECÁNICO Y CALENDARIO SEMANAL 
# ==============================================================================

# mapea la generalizacion de partes, a problemas especificos.
MAPA_ZONAS_GENERALIZADAS = {
    "generalizar a parte superior": {
        "patrones_afectados": {"empuje_horizontal_pecho", "empuje_vertical_hombro", "tiron_vertical_espalda", "tiron_horizontal_espalda"}
    },
    "generalizar a torso": {
        "patrones_afectados": {"sentadilla_y_cuadriceps", "cadera_e_isquiosurales", "tiron_horizontal_espalda", "core_abdomen"}
    },
    "generalizar a parte inferior": {
        "patrones_afectados": {"sentadilla_y_cuadriceps", "cadera_e_isquiosurales"}
    }
}
# Alternativas conservadoras estructuradas con sus propias restricciones para validación cruzada
ALTERNATIVAS_TERAPEUTICAS_VALIDADAS = {
    "sentadilla_y_cuadriceps": {
        "nombre": "Sentadilla isométrica en pared (Wall Sit) rango corto",
        "series": 3, "reps_min": 30, "reps_max": 45, "descanso_seg": 60, "met": 3.0,
        "restricciones": {"rodilla", "desgarre muscular"}
    },
    "cadera_e_isquiosurales": {
        "nombre": "Puente glúteo isométrico supino sin carga axial",
        "series": 3, "reps_min": 10, "reps_max": 12, "descanso_seg": 60, "met": 3.0,
        "restricciones": {"hernia discal", "columna", "cadera", "desgarre muscular"}
    },
    "empuje_horizontal_pecho": {
        "nombre": "Lagartija inclinada en pared con rango controlado",
        "series": 3, "reps_min": 12, "reps_max": 15, "descanso_seg": 60, "met": 2.8,
        "restricciones": {"hombro (manguito rotador)", "muneca / mano", "codo", "costillas"}
    },
    "empuje_vertical_hombro": {
        "nombre": "Retracción escapular de pie sin elevación por encima de 90°",
        "series": 3, "reps_min": 12, "reps_max": 15, "descanso_seg": 60, "met": 2.5,
        "restricciones": {"hombro (manguito rotador)", "cabeza / cuello", "espalda alta"}
    },
    "tiron_vertical_espalda": {
        "nombre": "Depresión escapular isométrica con brazos al costado",
        "series": 3, "reps_min": 12, "reps_max": 15, "descanso_seg": 60, "met": 2.5,
        "restricciones": {"hombro (manguito rotador)", "costillas", "espalda alta"}
    },
    "tiron_horizontal_espalda": {
        "nombre": "Retracción escapular sentado con pecho apoyado",
        "series": 3, "reps_min": 12, "reps_max": 15, "descanso_seg": 60, "met": 2.8,
        "restricciones": {"espalda alta", "costillas", "codo"}
    },
    "core_abdomen": {
        "nombre": "Activación diafragmática del transverso en decúbito supino",
        "series": 3, "reps_min": 10, "reps_max": 12, "descanso_seg": 45, "met": 2.2,
        "restricciones": {"costillas", "hernia discal"}
    }
}


def evaluar_ejercicio_por_patron(grupo_clave, lista_ejercicios, equipo_usuario, nivel_objetivo, lesiones_especificas_set, patrones_generalizados, tipo_restriccion):
    """
    Evalúa cada patrón devolviendo uno de los 4 estados clínicos:
    PERMITIDO_VALIDADO, SUSTITUCION_VALIDADA, REQUIERE_EVALUACION o ABSTENCION_POR_SEGURIDAD.
    """
    # 1. Si hay restricción documentada por médico en zona generalizada -> Abstención obligatoria
    if grupo_clave in patrones_generalizados and tipo_restriccion == "MEDICA":
        return {
            "estado_ejercicio": "ABSTENCION_POR_SEGURIDAD",
            "ejercicio": None,
            "motivo": "Bloqueo estricto por restricción médica documentada en la región anatómica."
        }
    # si no hay ejercicios para el equipo
    candidatos_equipo = [ej for ej in lista_ejercicios if ej["equipo"] == equipo_usuario]
    if not candidatos_equipo:
        return {
            "estado_ejercicio": "ABSTENCION_POR_SEGURIDAD",
            "ejercicio": None,
            "motivo": f"Sin ejercicios disponibles en catálogo para el equipo '{equipo_usuario}'."
        }

    orden_busqueda = {
        "avanzado": ["avanzado", "intermedio", "principiante"],
        "intermedio": ["intermedio", "principiante"],
        "principiante": ["principiante"]
    }.get(nivel_objetivo, ["principiante"])
    
    # Si el usuario reportó molestia generalizada no diagnosticada, buscamos opción de menor carga y exigimos evaluación
    en_zona_gen_usuario = (grupo_clave in patrones_generalizados and tipo_restriccion == "USUARIO")
    if en_zona_gen_usuario:
        orden_busqueda = ["principiante"]
    # 2. Evaluación contra el catálogo principal usando .isdisjoint()
    for niv in orden_busqueda:
        for ej in candidatos_equipo:
            if ej["nivel"] == niv and lesiones_especificas_set.isdisjoint(ej["restricciones"]):
                if en_zona_gen_usuario: # Si el patrón cae en una zona generalizada declarada como molestia por el usuario (USUARIO) o si se recurre a una alternativa conservadora validada.
                    return {
                        "estado_ejercicio": "REQUIERE_EVALUACION",
                        "ejercicio": copy.deepcopy(ej),
                        "motivo": "Molestia generalizada declarada por usuario; requiere prueba inicial sin dolor."
                    }
                elif niv == nivel_objetivo: # Cuando el ejercicio del nivel solicitado coincide con el equipo y no tiene conflictos con las lesiones registradas.
                    return {
                        "estado_ejercicio": "PERMITIDO_VALIDADO",
                        "ejercicio": copy.deepcopy(ej),
                        "motivo": f"Cumple nivel '{niv}', equipo '{equipo_usuario}' y carece de conflictos articulares."
                    }
                else: # Cuando el nivel original tenía conflicto articular pero otro nivel disponible para el mismo equipo sí pasa .isdisjoint()
                    return {
                        "estado_ejercicio": "SUSTITUCION_VALIDADA",
                        "ejercicio": copy.deepcopy(ej),
                        "motivo": f"El ejercicio '{nivel_objetivo}' presentaba restricción; se validó opción '{niv}' libre de conflicto."
                    }
    # 3. Evaluación de la alternativa terapéutica contra el MISMO conjunto de lesiones
    alt = ALTERNATIVAS_TERAPEUTICAS_VALIDADAS.get(grupo_clave)
    if alt and lesiones_especificas_set.isdisjoint(alt["restricciones"]) and tipo_restriccion != "MEDICA":
        ej_alt = {
            "id": f"ALT-{grupo_clave[:3].upper()}",
            "nombre": alt["nombre"],
            "grupo_clave": grupo_clave,
            "musculo_principal": candidatos_equipo[0]["musculo_principal"],
            "patron": candidatos_equipo[0]["patron"],
            "nivel": "adaptado",
            "equipo": equipo_usuario,
            "met": alt["met"],
            "series": alt["series"],
            "reps_min": alt["reps_min"],
            "reps_max": alt["reps_max"],
            "descanso_seg": alt["descanso_seg"],
            "restricciones": alt["restricciones"],
            "fuente": "Alternativa conservadora validada"
        }
        return {
            "estado_ejercicio": "REQUIERE_EVALUACION",
            "ejercicio": ej_alt,
            "motivo": "Opciones estándar restringidas; alternativa de bajo impacto compatible con restricciones declaradas."
        }
    # Si ninguna alternativa supera el filtro de lesiones -> Abstención total
    return {
        "estado_ejercicio": "ABSTENCION_POR_SEGURIDAD",
        "ejercicio": None,
        "motivo": "Tanto los ejercicios principales como las alternativas presentan conflicto con las lesiones registradas."
    }


def ejecutar_motor_biomecanico(perfil, catalogo_ejercicios, estado_nutricional):
    # Genera primero el calendario semanal real de 7 días y contabiliza las series reales
    if estado_nutricional == "DERIVACION":
        return {
            "estado_rutina": "DERIVACION",
            "esquema": None,
            "calendario_semanal": None,
            "volumen_semanal_real": None,
            "reglas": ["R-BIO-00: Rutina no generada por estado de DERIVACIÓN en el tamizaje clínico."]
        }

    equipo_usuario = normalizar_texto(perfil["lugar"]).replace(" ", "_")
    nivel_usuario = normalizar_texto(perfil["experiencia"])
    tipo_restriccion = perfil.get("tipo_restriccion_lesion", "USUARIO")

    lesiones_norm = {
        normalizar_texto(l) for l in perfil.get("lesiones", [])
        if normalizar_texto(l) not in ["", "ninguna"]
    }
    zonas_gen_activas = lesiones_norm & set(MAPA_ZONAS_GENERALIZADAS.keys())
    lesiones_esp_set = lesiones_norm - zonas_gen_activas

    patrones_gen_afectados = set()
    for zg in zonas_gen_activas:
        patrones_gen_afectados.update(MAPA_ZONAS_GENERALIZADAS[zg]["patrones_afectados"])

    decisiones_patron = {}
    reglas_bio = []
    estado_rutina = "NORMAL" if not lesiones_norm else "PRECAUCION"

    for grupo_clave, lista_ej in catalogo_ejercicios.items():
        res = evaluar_ejercicio_por_patron(
            grupo_clave, lista_ej, equipo_usuario, nivel_usuario,
            lesiones_esp_set, patrones_gen_afectados, tipo_restriccion
        )
        decisiones_patron[grupo_clave] = res
        if res["estado_ejercicio"] != "PERMITIDO_VALIDADO":
            estado_rutina = "PRECAUCION"
        reglas_bio.append(f"R-BIO-{grupo_clave[:4].upper()}: [{res['estado_ejercicio']}] {res['motivo']}")
    # Construcción del calendario semanal real (Lunes a Domingo)
    todos = list(catalogo_ejercicios.keys())
    torso = ["empuje_horizontal_pecho", "empuje_vertical_hombro", "tiron_vertical_espalda", "tiron_horizontal_espalda"]
    pierna_core = ["sentadilla_y_cuadriceps", "cadera_e_isquiosurales", "core_abdomen"]
    empuje = ["empuje_horizontal_pecho", "empuje_vertical_hombro"]
    tiron = ["tiron_vertical_espalda", "tiron_horizontal_espalda"]

    dias = int(perfil["dias_gym"])
    if dias == 2:
        esquema = "Full Body 2 Días (Frecuencia 2x)"
        plantilla = {
            "Lunes": ("Full Body A", todos), "Martes": ("Descanso", []), "Miércoles": ("Descanso", []),
            "Jueves": ("Full Body B", todos), "Viernes": ("Descanso", []), "Sábado": ("Descanso", []), "Domingo": ("Descanso", [])
        }
    elif dias == 3:
        esquema = "Full Body 3 Días (Frecuencia 3x)"
        plantilla = {
            "Lunes": ("Full Body A", todos), "Martes": ("Descanso", []), "Miércoles": ("Full Body B", todos),
            "Jueves": ("Descanso", []), "Viernes": ("Full Body C", todos), "Sábado": ("Descanso", []), "Domingo": ("Descanso", [])
        }
    elif dias == 4:
        esquema = "Torso / Pierna 4 Días (Frecuencia 2x real)"
        plantilla = {
            "Lunes": ("Torso A", torso), "Martes": ("Pierna y Core A", pierna_core), "Miércoles": ("Descanso", []),
            "Jueves": ("Torso B", torso), "Viernes": ("Pierna y Core B", pierna_core), "Sábado": ("Descanso", []), "Domingo": ("Descanso", [])
        }
    elif dias == 5:
        esquema = "Híbrido Torso/Pierna + Empuje/Tirón/Pierna 5 Días (Frecuencia 2x exacta en todos los patrones)"
        plantilla = {
            "Lunes": ("Torso Completo", torso), "Martes": ("Pierna y Core A", pierna_core), "Miércoles": ("Descanso", []),
            "Jueves": ("Empuje (Pecho/Hombro)", empuje), "Viernes": ("Tirón (Espalda)", tiron),
            "Sábado": ("Pierna y Core B", pierna_core), "Domingo": ("Descanso", [])
        }
    else:
        esquema = "Empuje / Tirón / Pierna 6 Días (PPL Frecuencia 2x real)"
        plantilla = {
            "Lunes": ("Empuje A", empuje), "Martes": ("Tirón A", tiron), "Miércoles": ("Pierna y Core A", pierna_core),
            "Jueves": ("Empuje B", empuje), "Viernes": ("Tirón B", tiron), "Sábado": ("Pierna y Core B", pierna_core), "Domingo": ("Descanso", [])
        }

    calendario_semanal = {}
    volumen_semanal_real = {
        g: {"series_reales": 0, "frecuencia_real": 0, "estado": decisiones_patron[g]["estado_ejercicio"]}
        for g in todos
    }

    for dia, (nombre_sesion, patrones_dia) in plantilla.items():
        if not patrones_dia:
            calendario_semanal[dia] = {"sesion": nombre_sesion, "ejercicios": [], "duracion_min": 0}
            continue

        lista_sesion = []
        seg_acumulados = 600 # 10 min calentamiento articular
        for pat in patrones_dia:
            dec = decisiones_patron[pat]
            ej_base = dec["ejercicio"]
            if ej_base is not None:
                ej_s = copy.deepcopy(ej_base)
                frec_esperada = 3 if dias == 3 else 2 
                # Si busca hipertrofia, es intermedio/avanzado y el ejercicio está 100% validado, asegura >=10 series/semana reales
                if (
                    perfil["objetivo"] == "Aumento de masa muscular"
                    and nivel_usuario in ["intermedio", "avanzado"]
                    and dec["estado_ejercicio"] == "PERMITIDO_VALIDADO"
                    and frec_esperada == 2
                    and perfil["tiempo_gym"] >= 45
                ):
                    ej_s["series"] = max(ej_s["series"], 5)

                seg_acumulados += ej_s["series"] * (45 + ej_s["descanso_seg"])
                lista_sesion.append({
                    "patron": pat,
                    "nombre": ej_s["nombre"],
                    "nivel": ej_s["nivel"].title(),
                    "series": ej_s["series"],
                    "reps": f"{ej_s['reps_min']}-{ej_s['reps_max']}",
                    "descanso_seg": ej_s["descanso_seg"],
                    "estado_seguridad": dec["estado_ejercicio"],
                    "justificacion": dec["motivo"]
                })
                volumen_semanal_real[pat]["series_reales"] += ej_s["series"]
                volumen_semanal_real[pat]["frecuencia_real"] += 1
            else:
                lista_sesion.append({
                    "patron": pat,
                    "nombre": "ABSTENCIÓN POR SEGURIDAD CLÍNICA",
                    "nivel": "N/A", "series": 0, "reps": "-", "descanso_seg": 0,
                    "estado_seguridad": "ABSTENCION_POR_SEGURIDAD",
                    "justificacion": dec["motivo"]
                })

        calendario_semanal[dia] = {
            "sesion": nombre_sesion,
            "ejercicios": lista_sesion,
            "duracion_min": round(seg_acumulados / 60.0)
        }

    return {
        "estado_rutina": estado_rutina,
        "esquema": esquema,
        "calendario_semanal": calendario_semanal,
        "volumen_semanal_real": volumen_semanal_real,
        "reglas": reglas_bio
    }


# ==============================================================================
# MOTOR DE OPTIMIZACIÓN COMBINATORIA (ALGORITMO GENÉTICO CON ROTACIÓN MULTI-DÍA)
# ==============================================================================

def filtrar_catalogo_seguro(catalogo, alergias_ui, preferencia_dieta):
    """
    Filtro obligatorio de seguridad alimentaria previo al Algoritmo Genético .
    Bloquea alérgenos declarados, derivados lácteos/trigo/gluten/soya y restricciones éticas.
    """
    tokens_usuario = set()
    entradas_brutas = [
        normalizar_texto(a) for a in alergias_ui
        if normalizar_texto(a) not in ["", "ninguna", "ninguno"]
    ]

    for token in entradas_brutas:
        tokens_usuario.add(token)
        for clave, sinonimos in MAPA_SINONIMOS_ALERGENOS.items():
            if token == clave or token in sinonimos:
                tokens_usuario.add(clave)
                tokens_usuario.update(sinonimos)

    pref_norm = normalizar_texto(preferencia_dieta)
    alimentos_seguros = []
    alimentos_excluidos_log = []
    # restricción dura previa antes de iniciar la optimización
    for al in catalogo:
         # descarta alimentos incompatibles con la preferencia alimentaria
        if "vegano" in pref_norm and al["apto_vegano"] != "si":
            alimentos_excluidos_log.append((al["nombre"], "Excluido por preferencia Vegana"))
            continue
        if "vegetariano" in pref_norm and al["apto_vegetariano"] != "si":
            alimentos_excluidos_log.append((al["nombre"], "Excluido por preferencia Vegetariana"))
            continue
        if "pescatariano" in pref_norm and al["apto_pescatariano"] != "si":
            alimentos_excluidos_log.append((al["nombre"], "Excluido por preferencia Pescatariana"))
            continue
         # conjunto expandido de alérgenos y derivados del usuario
        if tokens_usuario and not tokens_usuario.isdisjoint(al["palabras_clave"]):  # garantiza que la exclusión sea por coincidencia exacta de tokens
            coincidencias = sorted(list(tokens_usuario & al["palabras_clave"]))  # noqa: C414
            alimentos_excluidos_log.append((al["nombre"], f"Alérgeno/derivado detectado: {', '.join(coincidencias)}")) # registro de auditoría con el motivo exacto de cada exclusión.
            continue

        alimentos_seguros.append(al)
    """
    La cobertura de alérgenos y sus derivados se alinea con la FDA (FASTER Act, 9 alérgenos mayores)
    NOM-051-SCFI/SSA1 (etiquetado de alimentos en México).
    """
    return alimentos_seguros, alimentos_excluidos_log, tokens_usuario

"""Esta función recibe un cromosoma (individuo_gramos, un vector donde cada posición
indica cuántos gramos se asignan a cada alimento seguro) y calcula qué tan cerca está
de las metas. En este diseño se trata de un problema de minimización: mientras más
cercano a 0 sea fitness_total, mejor es la solución."""
def evaluar_individuo(individuo_gramos, alimentos, metas, num_comidas=3, ids_previos=None):
    """
    Evalúa cada solución verificando errores relativos, límites nutricionales,
    balance energético entre Desayuno y Comida/Cena, y variedad inter-día (rotación).
    """
    totales = {
        "calorias": 0.0, "proteina": 0.0, "grasa": 0.0, "carbs": 0.0,
        "fibra": 0.0, "sodio": 0.0, "azucar_total": 0.0, "azucar_libre": 0.0
    }
    categorias_presentes = set()
    num_activos = 0
    kcal_solo_desayuno = 0.0
    kcal_comida_cena = 0.0
    num_polvos_proteina = 0

    for i, gramos in enumerate(individuo_gramos):
        if gramos > 0:
            num_activos += 1
            al = alimentos[i]
            """Todos los nutrimentos del CSV están normalizados por cada 100g
            de porción comestible, siguiendo la convención internacional de USDA FoodData
            Central y el Sistema Mexicano de Alimentos Equivalentes (SMAE)"""
            factor = gramos / 100.0
            kcal_i = al["calorias"] * factor
            totales["calorias"] += kcal_i
            totales["proteina"] += al["proteina"] * factor
            totales["grasa"] += al["grasa"] * factor
            totales["carbs"] += al["carbs"] * factor
            totales["fibra"] += al["fibra"] * factor
            totales["sodio"] += al["sodio"] * factor
            totales["azucar_total"] += al["azucar_total"] * factor
            totales["azucar_libre"] += al["azucar_libre"] * factor
            categorias_presentes.add(al["categoria"])

            tc = set(al["tiempos_comida"])
            if "comida" in tc or "cena" in tc:
                kcal_comida_cena += kcal_i
            else:
                kcal_solo_desayuno += kcal_i
            if al["id"] in {"ALI-018", "ALI-019"}:
                num_polvos_proteina += 1
    # Errores relativos normalizados
    """Permite comparar magnitudes en escalas distintas (por ejemplo, miles de kcal
    frente a decenas de gramos de grasa) en una misma escala adimensional (0.05 = 5% de desviación).
    El uso de max(1.0, ...) es una protección numérica contra división entre cero."""
    err_cal = abs(metas["calorias"] - totales["calorias"]) / max(1.0, metas["calorias"])
    err_prot = abs(metas["proteina"] - totales["proteina"]) / max(1.0, metas["proteina"])
    err_grasa = abs(metas["grasa"] - totales["grasa"]) / max(1.0, metas["grasa"])
    err_carbs = abs(metas["carbs"] - totales["carbs"]) / max(1.0, metas["carbs"])
    # Penalizaciones por exceso de macronutrientes y restricciones de seguridad
    penalizacion_exceso_macros = 0.0
    if totales["proteina"] > metas["proteina"] * 1.12:
        penalizacion_exceso_macros += ((totales["proteina"] - metas["proteina"] * 1.12) / metas["proteina"]) * 1.5
    if totales["grasa"] > metas["grasa"] * 1.12:
        penalizacion_exceso_macros += ((totales["grasa"] - metas["grasa"] * 1.12) / metas["grasa"]) * 1.5

    penalizacion_restricciones = 0.0
    
    # 1. Fibra dietética obligatoria (>= 95% de la meta)
    """Fundamentado en la Ingesta Adecuada (AI) de las National Academies of Sciences,
    Engineering, and Medicine (NASEM — DRI)."""
    umbral_fibra = metas["fibra_min"] * 0.95
    if totales["fibra"] < umbral_fibra:
        penalizacion_restricciones += 1.5 * ((umbral_fibra - totales["fibra"]) / max(1.0, umbral_fibra))
    """Basado en el límite de reducción de riesgo de enfermedad crónica (CDRR)
    de NASEM y las Dietary Guidelines for Americans (DGA)."""
    # 2. Sodio máximo (<= 2300 mg)
    if totales["sodio"] > metas["sodio_max"]:
        penalizacion_restricciones += 1.5 * ((totales["sodio"] - metas["sodio_max"]) / metas["sodio_max"])
    """Basado en la directriz de ingesta de azúcares de la Organización Mundial de la
    Salud (OMS) y las DGA, evaluando únicamente azucar_libre para no penalizar los azúcares
    intrínsecos de frutas frescas y lácteos naturales."""
    # 3. Azúcar libre/añadido (<= 10% kcal totales)
    if totales["azucar_libre"] > metas["azucar_libre_max"]:
        penalizacion_restricciones += 1.5 * ((totales["azucar_libre"] - metas["azucar_libre_max"]) / max(1.0, metas["azucar_libre_max"]))
    else:
        penalizacion_restricciones += 0.05 * (totales["azucar_libre"] / max(1.0, metas["azucar_libre_max"]))
    """espaldado por las guías alimentarias poblacionales del Plato del Bien Comer
    (NOM-043-SSA2-2012) y USDA MyPlate, evitando dietas matemáticamente exactas
    pero nutricionalmente incompletas."""
    # 4. Grupos alimenticios obligatorios
    tiene_vegetal = "vegetal" in categorias_presentes
    tiene_fruta = "fruta" in categorias_presentes
    tiene_proteina = bool({"proteina", "leguminosa", "lacteo"} & categorias_presentes)
    tiene_carbohidrato = bool({"carbohidrato", "leguminosa"} & categorias_presentes)
    tiene_grasa = "grasa" in categorias_presentes

    if not tiene_vegetal: penalizacion_restricciones += 0.80
    if not tiene_fruta: penalizacion_restricciones += 0.50
    if not tiene_proteina: penalizacion_restricciones += 1.00
    if not tiene_carbohidrato: penalizacion_restricciones += 0.80
    if not tiene_grasa: penalizacion_restricciones += 0.50
    # 5. Rango de variedad diaria
    min_alimentos_dia = max(6, num_comidas * 2)
    max_alimentos_dia = min(len(alimentos), max(12, num_comidas * 3 + 2))
    if num_activos < min_alimentos_dia:
        penalizacion_restricciones += (min_alimentos_dia - num_activos) * 0.25
    elif num_activos > max_alimentos_dia:
        penalizacion_restricciones += (num_activos - max_alimentos_dia) * 0.20

    if len(categorias_presentes) < 5:
        penalizacion_restricciones += (5 - len(categorias_presentes)) * 0.15
    # 6. Balance culinario entre Desayuno y Comida/Cena y máximo 1 proteína en polvo por día
    # exigir que al menos el 55% de las calorías provengan de alimentos aptos para Comida/Cena
    # evita menús poco realistas cargados de batidos o solo alimentos de desayuno
    if num_polvos_proteina > 1:
        penalizacion_restricciones += 0.80 * (num_polvos_proteina - 1)
    limite_des_col = 0.40 if num_comidas == 3 else 0.50
    if totales["calorias"] > 0:
        if (kcal_solo_desayuno / totales["calorias"]) > limite_des_col:
            penalizacion_restricciones += ((kcal_solo_desayuno / totales["calorias"]) - limite_des_col) * 2.5
        if (kcal_comida_cena / totales["calorias"]) < 0.55:
            penalizacion_restricciones += (0.55 - (kcal_comida_cena / totales["calorias"])) * 2.5
    # 7. Penalización por repetir alimentos de opciones de días anteriores (rotación de menús)
    if ids_previos:
        repetidos = sum(1 for i, g in enumerate(individuo_gramos) if g > 0 and alimentos[i]["id"] in ids_previos)
        penalizacion_restricciones += repetidos * 0.14

    fitness_total = (1.2 * err_cal) + err_prot + err_grasa + err_carbs + penalizacion_exceso_macros + penalizacion_restricciones
    # Verifica de forma independiente los 9 criterios obligatorios
    criterios_individuales = {
        "calorias_dentro_10pct": err_cal <= 0.10,
        "proteina_dentro_10pct": err_prot <= 0.10,
        "grasa_dentro_12pct": err_grasa <= 0.12,
        "carbs_dentro_12pct": err_carbs <= 0.12,
        "fibra_suficiente": totales["fibra"] >= umbral_fibra,
        "sodio_bajo_limite": totales["sodio"] <= metas["sodio_max"],
        "azucar_libre_bajo_limite": totales["azucar_libre"] <= metas["azucar_libre_max"],
        "grupos_alimenticios_completos": all([tiene_vegetal, tiene_fruta, tiene_proteina, tiene_carbohidrato, tiene_grasa]),
        "variedad_adecuada": min_alimentos_dia <= num_activos <= max_alimentos_dia
    }

    errores_relativos = {
        "calorias_pct": err_cal * 100.0,
        "proteina_pct": err_prot * 100.0,
        "grasa_pct": err_grasa * 100.0,
        "carbs_pct": err_carbs * 100.0
    }

    return fitness_total, totales, criterios_individuales, errores_relativos, categorias_presentes


def crear_individuo_semilla(alimentos, metas, num_comidas, usar_recomendadas=True):
    """garantiza desde la generación 0 al menos un alimento de cada uno de los 5 grupos esenciales,
    restringe cada gen a su rango realista [porcion_min_g, porcion_max_g] """
    num_al = len(alimentos)
    ind = [0.0] * num_al # crea la dieta en blanco.
    por_cat = {}
    for idx, al in enumerate(alimentos): # agrupa los indices de los alimentos segun su categoria
        por_cat.setdefault(al["categoria"], []).append(idx) # si la cagegoria no existe, la crea y agrega el indice del alimento

    grupos_esenciales = [ # asegurar los 5 grupos alimenticios esenciales en la dieta inicial
        ["proteina", "leguminosa", "lacteo"],
        ["carbohidrato", "leguminosa"],
        ["vegetal"],
        ["fruta"],
        ["grasa"]
    ]
    """
    Para cada grupo esencial, arma una lista "candidatos" con todos los indices de alimentos que 
    pertenecen a esas categorias y que no hayan sido elegidos previamente.
    Toma uno al azar "random" y lo guarda en elegidos (con se se evitan repetciones).
    Esto garantiza 5 alimentos distintos cubriendo todos los grupos. 
    """
    elegidos = set()
    """
    for c in opciones_cat: recorre cada categoria valida del grupo 
    for i in por_cat.get(c, []): recorre cada indice de alimento que pertenece a esa categoria
    if i not in elegidos: asegura que no se repita un alimento ya elegido
    i agrega el indice del alimento a la lista de candidatos para ese grupo esencial
    """
    for opciones_cat in grupos_esenciales:
        candidatos = [i for c in opciones_cat for i in por_cat.get(c, []) if i not in elegidos]
        if candidatos:
            elegidos.add(random.choice(candidatos))
    """
    Decide cuantos alimentos diferentes tendar el menu del dia, segun el numero de comidas elegido.
    para 3 comidas: minimo 7 alimentos, maximo 10 alimentos
    para 4 comidas: minimo 9 alimentos, maximo 13 alimentos
    para 5 comidas: minimo 11 alimentos, maximo 16 alimentos
    min(num_al, ...) asegura que no se elija un numero mayor al total de alimentos disponibles.
    """
    meta_activos = min(num_al, random.randint(max(7, num_comidas * 2 + 1), max(10, num_comidas * 3 + 1)))
    """
    Crea una bolsa con los alimentos que sobraron y descarta los de categoría "postre" 
    para que la población inicial arranque con comida base nutritiva
    """
    restantes = [i for i in range(num_al) if i not in elegidos and alimentos[i]["categoria"] != "postre"]
    """
    Saca ingredientes al azar de resestantes y los pasa a elegidos, hasta completar la 
    meta_activos. y lo borra de restantes para no ser eleguido de nuevo.
    """
    while len(elegidos) < meta_activos and restantes:
        pick = random.choice(restantes)
        elegidos.add(pick)
        restantes.remove(pick)
    """
    Llena los ceros de ind, solo con los alimentos eleguidos, a traves de dos formas.
    1 Si usar_recomendadas es True, toma la porcion recomendada y le aplica un 
    factor aleatorio entre 0.85 y 1.25
    2 Si usar_recomendadas es False, toma un valor aleatorio entre la porcion
    minima y maxima del alimento.
    En ambos casos, redondea a múltiplos de 5g para que sean pesables en una 
    báscula de cocina y asegura que no se salga de los límites de porción mínima y máxima.
    """
    for idx in elegidos:
        al = alimentos[idx]
        if usar_recomendadas:
            # 0.85 = 15% menos. 1.25 = 25% más.
            base = al["porcion_rec_g"] * random.uniform(0.85, 1.25)
            # discretiza las cantidades en múltiplos de 5g (round(... / 5.0) * 5.0) para que sean pesables en una báscula de cocina
            ind[idx] = round(min(al["porcion_max_g"], max(al["porcion_min_g"], base)) / 5.0) * 5.0
        else:
            val = random.uniform(al["porcion_min_g"], al["porcion_max_g"])
            ind[idx] = round(val / 5.0) * 5.0
    """
    Suma las calorias totales de la dieta armada. Divide cada gramaje del alimento seleccionado
    entre 100.  esto por que los valores en el csv esta por cada 100g.
    """
    cal_actual = sum(alimentos[i]["calorias"] * (ind[i] / 100.0) for i in elegidos)
    if cal_actual > 0:
        """
        calcula el factor de ajuste. 
        ej. si la meta es 2000 kcal y la dieta sumo 1600 kcal, ratio = 2000 / 1600 = 1.25.
        significa que hay que subir las porciones un 25% mas para llegar a la meta. 
        """
        ratio = metas["calorias"] / cal_actual
        for idx in elegidos:
            al = alimentos[idx]
            # freno para no deformar las dietas. pueden encogerse un maximo de 40% o crecer un 60%
            nuevo_g = ind[idx] * min(1.6, max(0.6, ratio))
            # vuelve a encerrar cada peso nuevo en el rango de porcion_min_g y porcion_max_g, y redondea a múltiplos de 5g
            ind[idx] = round(min(al["porcion_max_g"], max(al["porcion_min_g"], nuevo_g)) / 5.0) * 5.0

    return ind

# Toma 3 individuos al azar de la población evaluada y selecciona al de menor error (fitness_total) como padre.
"""
Cada competidor es una tupla de 6 posiciones.
0: fit (nmero decimal) que indica el error total.
1. ind (lista) los gramos asignados a cada elemento (adn)
2. tot (diccionario) suma real de calorias, macros, fibra, sodio y azucares del dia.
3. crit (diccionario) cheklist con true/false de los 9 criterios obligaorios
4. err_rel (diccionario) porcentaje de error frente a la meta de calorias y macros
5. cats (set) que categorias de alimentos distintas contiene la dieta. 
"""
def seleccion_por_torneo(evaluaciones, k=3):
    """
    saca 3 individuos al azar sin repetir.
    el min es por si alguna razón la población es menor a 3, para que no falle.
    """
    competidores = random.sample(evaluaciones, k=min(k, len(evaluaciones)))
    competidores.sort(key=lambda x: x[0]) # ordena por fitness_total (menor es mejor)
    # devuelve una copia profunda del cromosoma del mejor competidor 
    # [0] es el ganador y [1] es la lista de gramos del individuo
    return copy.deepcopy(competidores[0][1])

"""
Modifica de forma controlada una dieta recien creada (hijo), para explorar nuevas combinaciones.
Lo hace sin romper limites de porcion ni la variedad de alimentos.
Evalua 3 mutaciones distintas (ajustar gramos, agregar un alimento, quitar o intercambiar un alimento)
"""
def mutar_individuo_multivariado(hijo, alimentos, num_comidas):
    """
    enumerate (hijo) recorre la lista de gramos del hijo y entrega la posicion del alimento (i)
    y cuantos gramos tiene asignados (g). Si g > 0, significa que el alimento está activo en la dieta.
    """
    activos = [i for i, g in enumerate(hijo) if g > 0] # ingrediente que forman parte de la dieta
    inactivos = [i for i, g in enumerate(hijo) if g == 0] # ingrediente que no forman parte de la dieta
    # mutacion 1: subir o bajar porciones (70% de probabilidad)
    if activos and random.random() < 0.70: # verfica que haya al menos un alimento activa y determina la probabilidad
        for idx in random.sample(activos, k=min(2, len(activos))): # escoge 2 alimentos distitntos del menu acutal
            al = alimentos[idx]
            # decide que "empujon" aleatorio  dar. ej, quitar 15g, aumentar 25g.
            delta = random.choice([-25.0, -15.0, -10.0, 10.0, 15.0, 25.0, 35.0]) 
            # suma delta a a porcion actual y encierra el restultado dentro del rango de limites
            nuevo_val = min(al["porcion_max_g"], max(al["porcion_min_g"], hijo[idx] + delta))
            hijo[idx] = round(nuevo_val / 5.0) * 5.0 # redondeo a múltiplos de 5g
    # mutacion 2: agregar un alimento nuevo (35% de probabilidad) 
    max_permitidos = max(12, num_comidas * 3 + 2) # calcula el maximo de alimentos distintos permitidos.
    # 3 condiciones, que existan alimentos sin usar, que la dieta tengo menos alimentso que el tope maximo, y que cumpla el 35%
    if inactivos and len(activos) < max_permitidos and random.random() < 0.35:
        nuevo_idx = random.choice(inactivos) # escogue un alimento al azar de los no seleccionados
        hijo[nuevo_idx] = alimentos[nuevo_idx]["porcion_rec_g"]

    # mutacion 3: quitar o intercambiar un alimento (30% de probabilidad)
    # Calcula el minimo de ingredientes diaros. 6 para 3 comidas, 8 para 4, 10 para 5.
    min_permitidos = max(6, num_comidas * 2)
    # se activa si la dieta tiene mas ingredientes qeu el minimo y se cumple la probabilidad de 30%
    if len(activos) > min_permitidos and random.random() < 0.30:
        quitar_idx = random.choice(activos) # eligue un alimento al azar de los activos
        hijo[quitar_idx] = 0.0 # lo quita de la dieta (pone 0g)
        # una vez borrado lanza un 50% de probabilidad de remplazo y verifica que haya aun alientos inactivos
        if inactivos and random.random() < 0.50: 
            poner_idx = random.choice(inactivos)
            hijo[poner_idx] = alimentos[poner_idx]["porcion_rec_g"]

    return hijo

# busqueda local
# algoritmo memético
# mecanismo mediante una solucion individual se perfecciona a si mismo explorando su entorno
# toma la dieta ganadora y hace ajustes de 5 o 10 gramos para acelerar las metas exactas.
# esta funcion no quita ni agrega solo afina.
def refinar_porciones_locales(individuo, alimentos, metas, num_comidas, pasos=45):
    mejor_ind = copy.deepcopy(individuo) # crea un clon independiente de la dieta ganadora para probar cambios
    """
    Calcula el error actual de la dieta antes de iniciar la busqueda local.
    los guiones bajos se ocupan para decir que ignore esos 4 valores y solo importa guardar el primero
    """
    mejor_fit, _, _, _, _ = evaluar_individuo(mejor_ind, alimentos, metas, num_comidas)
    activos = [i for i, g in enumerate(mejor_ind) if g > 0] # anota las posiciones de los alimentos que ya estan en el menu
    # puede dar 45 vueltas revisando toda la lista de alimentos activos. 
    # el _ indica que no necesita saber en que numero de vuelta va, solo repetir el bloque.
    for _ in range(pasos):
        hubo_mejora = False # foco indicador, si durante la vuelta no hubo ningun ajuste el algoritmo sabra que no tiene mejora y saldra
        for idx in activos:
            al = alimentos[idx]
            """
            por cada ingrediente del menu, prueba 4 ajustes quitar o sumar 5 o 10g.
            """
            for delta in [-10.0, -5.0, 5.0, 10.0]: 
                cand_g = mejor_ind[idx] + delta # calcula el peso candidato si se aplica ese cambio. ej. pollo a 150g + 5g = 155g.
                """
                verifica que el nuevo peso no rompa los limites minimo ni maximo permitido. 
                Si se sale del rango descarga esa prueba y pasa al siguiente ajuste.
                """
                if al["porcion_min_g"] <= cand_g <= al["porcion_max_g"]: 
                    orig_g = mejor_ind[idx] # guarda el valor original antes de modificarlo.
                    mejor_ind[idx] = cand_g # aplica el cambio temporal y vuelve a calificar el individuo para obtener el nuevo error (fit)
                    fit_c, _, _, _, _ = evaluar_individuo(mejor_ind, alimentos, metas, num_comidas)
                    """
                    compara el error del individuo candidato con el error del individuo mejorado.
                    Si es mejor, actualiza el individuo mejorado y marca que hubo mejora.
                    """
                    if fit_c < mejor_fit - 1e-5: # comprueba si hubo una mejora real.
                        mejor_fit = fit_c # si hubo mejora, deja el nuevo peso y enciende el indicador
                        hubo_mejora = True
                    else:
                        mejor_ind[idx] = orig_g # si empeoro o no hubo mejora deja el peso original.
        if not hubo_mejora:
            break
    return mejor_ind


def distribuir_menu_por_comidas(individuo_gramos, alimentos, num_comidas, metas):
    # Esquema de comidas
    """
    define el molde dependiendo de cuantas comidas selecciono el usuario.
    3 datos: 1 titulo, 2 etiqueta tecnica que viene en el csv, 3 porcentaje de calorias 
    y proteinas que le corresponde suamndo siempre 1 = 100$
    """
    if num_comidas == 3:
        esquema_comidas = [("Desayuno", "desayuno", 0.30), ("Comida", "comida", 0.40), ("Cena", "cena", 0.30)]
    elif num_comidas == 4:
        esquema_comidas = [("Desayuno", "desayuno", 0.25), ("Comida", "comida", 0.35), ("Colación", "colacion", 0.15), ("Cena", "cena", 0.25)]
    else:
        # Alineado con el posicionamiento de la ISSN sobre frecuencia de comidas: el reparto responde a adherencia y saciedad, no a una obligación metabólica rígida
        esquema_comidas = [
            ("Desayuno", "desayuno", 0.25), ("Colación Matutina", "colacion", 0.10),
            ("Comida", "comida", 0.35), ("Colación Vespertina", "colacion", 0.10), ("Cena", "cena", 0.20)
        ]

    etiquetas_activas = {et for _, et, _ in esquema_comidas} # extrae solo el dato 2 (etiqueta) y arma un conjutno sin repetidos ej. 3 comidas = {"desayuno", "comida", "cena"}
    # crea una ficha vacia para cada comida con su meta. ej meta = 2000kcal. y desayuno tiene 30% sus calorias meta seran 600 kcal
    tiempos = {} 
    for nombre_mostrar, etiqueta_csv, pct_meta in esquema_comidas:
        tiempos[nombre_mostrar] = {
            "etiqueta": etiqueta_csv, "pct_meta": pct_meta,
            "calorias_meta": round(metas["calorias"] * pct_meta),
            "proteina_meta": round(metas["proteina"] * pct_meta),
            "calorias_actual": 0.0, "proteina_actual": 0.0, "grasa_actual": 0.0,
            "carbs_actual": 0.0, "fibra_actual": 0.0, "items": [] # items es donde se guardara la comida.
        }
    # ordena los alimentos de mas exigentos y "pesados"  al mas facil de acomodar.
    """
    reune los ingredientes que si salieron en la dieta. y guarda un paquete de 3 cosas.
    1. diccionario del alimento x[0] 
    2. sus gramos x[1]
    3. en cuantos tiempos activos del dia pueden servirse x[2]
    ej del 3. si un alimento solo esta en desayuno tendra 1, mientras que aguacate 
    que puede servirse en desayuno, comida y cena, tendra 3.
    """
    bloques = []
    for idx, gramos in enumerate(individuo_gramos):
        if gramos > 0: # saber si esta activo
            al = alimentos[idx]
            tiempos_validos = [t for t in al["tiempos_comida"] if t in etiquetas_activas]
            bloques.append((al, gramos, len(tiempos_validos)))
    """
    Ordena la lista usando 2 reglas. 
    primera regla: x[2] (de menor a mayor). acomoda primero los alimentos menos flexibles.
    es decir que solo tienen 1 tiempo de comida.
    segunda regla: -calorias para inveritr el orden a mayor a menor.
    si dos alimentos empatan en flexibilidad el signo menos hace que python ponga primero
    al que mas aporta mas calorias. asi los platos fuertes como pollo se ubican antes que
    ligeros como espinacas.
    """
    bloques.sort(key=lambda x: (x[2], -(x[0]["calorias"] * (x[1] / 100.0))))
    
    # en el csv los valores vienen por cada 100g, calcula cuanta caloria, proeina,grada.. etc aporta la porcion en g de ese alimento
    for al, g, _ in bloques:
        kcal_item = al["calorias"] * (g / 100.0)
        prot_item = al["proteina"] * (g / 100.0)
        grasa_item = al["grasa"] * (g / 100.0)
        carbs_item = al["carbs"] * (g / 100.0)
        fibra_item = al["fibra"] * (g / 100.0)
        # revisa los platos del dia y anota unicamento aquellos donde el alimento encaja ej. pechuga en comida y cena
        compatibles = [nom for nom, info in tiempos.items() if info["etiqueta"] in al["tiempos_comida"]]
        # si eliguio un alimento etiquetado como colacion. y 3 comidas no hay colacion, 
        # la lista quedara vacia, permite colocarlo en cualquiera de las comidas disponibles para no perder el alimento ni romper el programa
        if not compatibles: 
            compatibles = list(tiempos.keys())
        """
        Decide entre las comidas, ej. pollo ir a comida o a cena.
        simula que pasaria si lo pusiera en cada uno y calcula el costo (mientras mas bajo el numero menor)
        """
        def costo_asignacion(nom_t):
            info_t = tiempos[nom_t]
            nueva_cal = info_t["calorias_actual"] + kcal_item  # noqa: B023
            ratio_cal = nueva_cal / max(1.0, info_t["calorias_meta"])
            exceso = max(0.0, ratio_cal - 1.05) * 2.0 # permite que una comida pase hasta un 5% sin "multa"
            ratio_prot = (info_t["proteina_actual"] + prot_item) / max(1.0, info_t["proteina_meta"])  # noqa: B023
            misma_cat = sum(1 for it in info_t["items"] if it["categoria"] == al["categoria"]) * 0.25  # noqa: B023
            """
            ratio cal * 65 (llenadodo calorico). divide las calorias que tendria ese plato entre su
            meta calorica. si la cena esta en 20% y comida en 90%, la cena cuesta mucho menos y atra el alimento.
            ratio_prop * 0.20 (reparto de proteina). mide que tan llena quedaria la meta de proteina
            de ese plato, evitando que toda la proteina del dia termine cncentrada en una sola comida.
            misma_cat * 0.25 (evita categorias repetidas). cuanta cuantos ingredientes de la misma 
            categoria ya tiene ese plato (fruta o proteina), y suma 0.25 por cada una.
            len(info_t["items"]) * 0.08 (equilibrio de cantidad de ingredientes). suma 
            una pequeña penalizacion por cada item ya servido para que el numero de ingredientes
            sea parejo.
            """
            return (ratio_cal * 0.65) + exceso + (ratio_prot * 0.20) + misma_cat + (len(info_t["items"]) * 0.08)
        # evalua cada comida compatible con la formula y eligue la que obtuvo el costo mas bajo
        mejor_tiempo = min(compatibles, key=costo_asignacion)
        
        info_sel = tiempos[mejor_tiempo]
        # busca dentro de los items ya servidos ene l plato eleguido si existe algo con el mismo nombre.
        # si lo encuentra, lo devuelve, si no exite, devuelve none.
        existente = next((it for it in info_sel["items"] if it["nombre"] == al["nombre"]), None)
        """
        si el plato ya exisita suma las cantidades sobre la misma fila para evitar duplicarlo.
        si es nuevo agrega su ficha redondeada (gramas y calorias en enteros, macros con 1 decimal)
        """
        if existente:
            existente["gramos"] += round(g)
            existente["kcal"] += round(kcal_item)
            existente["prot"] = round(existente["prot"] + prot_item, 1)
            existente["grasa"] = round(existente["grasa"] + grasa_item, 1)
            existente["carbs"] = round(existente["carbs"] + carbs_item, 1)
            existente["fibra"] = round(existente["fibra"] + fibra_item, 1)
        else:
            info_sel["items"].append({
                "nombre": al["nombre"], "estado": al["estado"], "categoria": al["categoria"],
                "gramos": round(g), "kcal": round(kcal_item), "prot": round(prot_item, 1),
                "grasa": round(grasa_item, 1), "carbs": round(carbs_item, 1), "fibra": round(fibra_item, 1)
            })
        # suma los valores exatos de cada info. esto para que el siguiente alimento del ciclo tome su
        # decision viendo el plato ya actualizado. 
        info_sel["calorias_actual"] += kcal_item
        info_sel["proteina_actual"] += prot_item
        info_sel["grasa_actual"] += grasa_item
        info_sel["carbs_actual"] += carbs_item
        info_sel["fibra_actual"] += fibra_item

    return tiempos


def ejecutar_algoritmo_genetico_auditado(metas, catalogo_bruto, perfil, generaciones=180, tam_poblacion=80, semilla=SEMILLA_GLOBAL, num_menus=1):
    """
    Genera 1 o varios menús diarios rotativos (ej. num_menus=3 para rotación semanal A/B/C)
    forzando variedad de ingredientes entre días para evitar monotonía alimentaria.
    """
    t_inicio = time.time() # hora exacta en segundos antes de ejeecutar los calculos
    num_comidas = int(perfil.get("comidas", 3)) # lee cuantas comidas eliguio el usuario 3 por defecto
    # limpia el catalogo quitando alimentos prohibidos por alergias o preferenicas.
    # devuelve la lista segura (alimentos), el historial de que se elimino y porque (log)
    # y las palabras de alergenos bloqueadas por tokens_alegia
    alimentos, excluidos_log, tokens_alergia = filtrar_catalogo_seguro(
        catalogo_bruto, perfil.get("alergias", []), perfil.get("preferencia_dieta", "Omnívoro")
    )
    # comprueba antes de arrangar de catalogo suficiente
    cats_disp = {al["categoria"] for al in alimentos} # crea un conjunto de las categorias que sobrevivieron a los filtros
    grupos_ok = ( # revisa que sigan existiendo 5 pilares nutricionales obligatorios
        "vegetal" in cats_disp and "fruta" in cats_disp and "grasa" in cats_disp
        and bool({"proteina", "leguminosa", "lacteo"} & cats_disp)
        and bool({"carbohidrato", "leguminosa"} & cats_disp)
    )
    if len(alimentos) < 8 or not grupos_ok:
        """
        si quedaron menos de 8 alimentos o falta cualquiera de los 5 grupos detiene el proceso.
        """
        return {
            "estado_solucion": "CATALOGO_INSUFICIENTE",
            "cumple_todos_criterios": False,
            "mensaje": f"El catálogo filtrado ({len(alimentos)} alimentos seguros) es insuficiente para cubrir todos los grupos nutricionales.",
            "excluidos_log": excluidos_log,
            "menus_rotativos": []
        }

    # titulos de las 3 opciones rotativas
    etiquetas_dias = [
        "MENÚ OPCIÓN A (Lunes y Jueves)",
        "MENÚ OPCIÓN B (Martes y Viernes)",
        "MENÚ OPCIÓN C (Miércoles, Sábado y Domingo)"
    ]
    menus_generados = []
    # memoria semanal. empieza vacia, conforme termina el menu A, guarda los IDs de sus alimentos
    # para que el menu B reciba una pequeña multa si los repite.
    ids_usados_acumulados = set() 
    # guarda el mejor puntuaje generacion por generacion
    historial_fitness = []
    # sembrar la poblacion de cada menu
    # se repite una vez por cada menu solicitado
    for idx_menu in range(num_menus):
        # fija la semilla en 42 para el menu A, 143 el B y 244 el C.
        # si se corre el mismo perfil dos veces se obtiene los mismo resultados
        # los menos parten de tiradas aleatorias diferentes.
        semilla_actual = semilla + (idx_menu * 101) 
        random.seed(semilla_actual)
        np.random.seed(semilla_actual)

        poblacion = [# crea 80 dietas iniciales
            # usar_recomendadas, hace que las primeras 48 (60%) nazcan cerca de las porciones recomendadas
            # y las otras 32 se establezcan con porciones libres dentro de sus limitaciones.
            crear_individuo_semilla(alimentos, metas, num_comidas, usar_recomendadas=(i < int(tam_poblacion * 0.60)))
            for i in range(tam_poblacion)
        ]
        mejor_global = None
        mejor_fit_global = float("inf")
        # calcula cuantas dietas campeonas pasaran a la siguiente generacion (10%)  8 de las 8 y nunca menor que 2
        num_elites = max(2, int(tam_poblacion * 0.10)) 

        for _ in range(generaciones):
            evaluaciones = []
            # califica las 80 dietas, y toma en cuenta ids_usados_acumulados
            # para evitar repetir menus previos, y las ordena de menor a mayor error
            for ind in poblacion:
                fit, tot, crit, err_rel, cats = evaluar_individuo(
                    ind, alimentos, metas, num_comidas, ids_previos=ids_usados_acumulados
                )
                evaluaciones.append((fit, ind, tot, crit, err_rel, cats))

            evaluaciones.sort(key=lambda x: x[0])
            if evaluaciones[0][0] < mejor_fit_global:
                mejor_fit_global = evaluaciones[0][0]
                mejor_global = copy.deepcopy(evaluaciones[0][1]) # si la mejor dieta de esa generacion rompe record historico

            if idx_menu == 0: # si se esta ocontruyenbdo el menu A anota ese record en historial para graficar como bajo el error.
                historial_fitness.append(mejor_fit_global)
            # elitismo. copia las 8 mehores directo a la siguiente generacion
            nueva_pob = [copy.deepcopy(x[1]) for x in evaluaciones[:num_elites]]
            """
            Mientras falten individuos, eligue dos padres por toneo de 3. y fabrica un hijo
            tirando una probabilidad de 50% por cada alimento, y con un 45% le aplica
            la mutacion multivariada.
            """
            while len(nueva_pob) < tam_poblacion:
                p1 = seleccion_por_torneo(evaluaciones, k=3)
                p2 = seleccion_por_torneo(evaluaciones, k=3)
                hijo = [p1[j] if random.random() < 0.5 else p2[j] for j in range(len(alimentos))]
                if random.random() < 0.45:
                    hijo = mutar_individuo_multivariado(hijo, alimentos, num_comidas)
                nueva_pob.append(hijo)
            poblacion = nueva_pob # sustituye la vieja poblacion.
            
        # cuando acaban las 180 generaciones de un menu.
        #pasa al mejor por el refinamiento. 
        mejor_global = refinar_porciones_locales(mejor_global, alimentos, metas, num_comidas, pasos=45)
        # vuelve a evaluar sin pasar por ids_precios, para obtener su puntuaje y metricas nutricionales
        # reales sin la penalizacion de rotacion
        fit_final, totales_final, criterios_ind, errores_pct, cats_presentes = evaluar_individuo(
            mejor_global, alimentos, metas, num_comidas
        )
        # revisa ls 9 criterios obligatorios y devuelve true si los 9 fueron probados
        cumple_todo = all(criterios_ind.values())
        # reparte los alimentos desayuno, comida, cena y colaciones. registra los IDs
        # de todos los alimentos usados en ids_usados_acumulados (para el siguiente menu)
        # guarda todo en menus_generados
        dist_comidas = distribuir_menu_por_comidas(mejor_global, alimentos, num_comidas, metas)

        for i_al, g_al in enumerate(mejor_global):
            if g_al > 0:
                ids_usados_acumulados.add(alimentos[i_al]["id"])

        menus_generados.append({
            "titulo_opcion": etiquetas_dias[idx_menu] if idx_menu < len(etiquetas_dias) else f"MENÚ OPCIÓN {idx_menu+1}",
            "cumple_todos_criterios": cumple_todo,
            "fitness_final": fit_final,
            "individuo_gramos": mejor_global,
            "totales": totales_final,
            "criterios_individuales": criterios_ind,
            "errores_pct": errores_pct,
            "categorias_presentes": cats_presentes,
            "distribucion_comidas": dist_comidas
        })
    # empaqeutas la respuesta para app.py
    menu_base = menus_generados[0] # toma el menu opcion A como referencia principal.
    # para etiquetar su estado y colocar sus totales.
    estado_solucion = (
        "SOLUCIÓN QUE CUMPLE LOS CRITERIOS ESTABLECIDOS"
        if menu_base["cumple_todos_criterios"] else
        "NO CUMPLE TODOS LOS CRITERIOS - REQUIERE AJUSTE"
    )
    """
    incluye la lista completa de A, B y C de menus rotativos, alimentos unicos semana 
    (cuantos ingredientes distinto se usaron sumando toda la semana)
    Registro de exclusion de alergias, el historial de fitness, y el tiempo
    total de ejecucion redondeado en 3 decimales.
    """
   
    return {
        "estado_solucion": estado_solucion,
        "cumple_todos_criterios": menu_base["cumple_todos_criterios"],
        "fitness_final": menu_base["fitness_final"],
        "individuo_gramos": menu_base["individuo_gramos"],
        "alimentos_seguros": alimentos,
        "totales": menu_base["totales"],
        "criterios_individuales": menu_base["criterios_individuales"],
        "errores_pct": menu_base["errores_pct"],
        "categorias_presentes": menu_base["categorias_presentes"],
        "distribucion_comidas": menu_base["distribucion_comidas"],
        "menus_rotativos": menus_generados,
        "alimentos_unicos_semana": len(ids_usados_acumulados),
        "excluidos_log": excluidos_log,
        "tokens_alergia_bloqueados": tokens_alergia,
        "tiempo_ejecucion_seg": round(time.time() - t_inicio, 3),
        "historial_fitness": historial_fitness
    }