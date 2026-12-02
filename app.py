import io
import json

import pandas as pd  # leer los CSV
import plotly.graph_objects as go
import streamlit as st

from motor_experto import (
    COLUMNAS_ALIMENTOS,  # noqa: F401, RUF100
    COLUMNAS_EJERCICIOS,  # noqa: F401, RUF100
    cargar_csv_interno,  # noqa: F401, RUF100
    ejecutar_algoritmo_genetico_auditado,
    ejecutar_motor_biomecanico,
    ejecutar_motor_inferencia_nutricional,
    procesar_catalogos,
)

st.set_page_config(
    page_title="Sistema Experto: Nutrición y Entrenamiento",
    layout="wide",
    initial_sidebar_state="expanded",
)
# --- CONDICIÓN CLÍNICA PRIORITARIA ---

#Enfermedad Renal: Las guías clínicas como KDIGO  restringen el consumo elevado de proteínas
#1.4-2.0 g/kg sugeridos para deportistas) debido al riesgo de hiperfiltración glomerular.
#Embarazo y Lactancia: Las Ingestas Dietéticas de Referencia (DRI) de las National
#Academies of Sciences, Engineering, and Medicine (NASEM) establecen requerimientos
#energéticos por trimestre y micronutrientes específicos que exceden el alcance de fórmulas generales.
#Patología Metabólica / Diabetes Descontrolada: Los estándares de la American Diabetes Association (ADA)
#exigen titulación clínica individualizada de carbohidratos y control glucémico.
#Lesión Aguda sin Alta Médica: Los protocolos de cribado previo a la participación
#deportiva del ACSM contraindican prescribir ejercicio ante lesiones agudas sin valoración
#médica previa.

OPCIONES_CONDICION = [
    "Ninguna",
    "Enfermedad Renal",
    "Embarazo",
    "Lactancia",
    "Patología Metabólica / Diabetes Descontrolada",
    "Lesión Aguda sin Alta Médica",
]
OPCIONES_ACTIVIDAD = ["Sedentario", "Ligero", "Moderado", "Alto"]
OPCIONES_EXPERIENCIA = ["Principiante", "Intermedio", "Avanzado"]
OPCIONES_LUGAR = ["Gimnasio", "Casa con equipo", "Casa sin equipo"]
OPCIONES_OBJETIVO = ["Pérdida de grasa", "Mantenimiento", "Aumento de masa muscular"]
# categorías nutricionales de la Academy of Nutrition and Dietetics.
OPCIONES_DIETA = [
    "Omnívoro (Come de todo)",
    "Vegetariano (Come huevo/leche, no carne)",
    "Vegano (100% plantas)",
    "Pescatariano (No carne, solo pescado)",
]
# FDA (Food and Drug Administration — Ley FASTER): Define alérgenos principales
OPCIONES_ALERGIAS = [
    "Lácteos", "Gluten", "Trigo", "Huevo", "Soya",
    "Cacahuate", "Frutos Secos", "Pescado", "Mariscos", "Sésamo",
]

OPCIONES_LESIONES = [
    "Generalizar a Parte Superior", "Cabeza / Cuello", "Hombro (Manguito rotador)", "Codo", "Muñeca / Mano",
    "Generalizar a Torso", "Costillas", "Columna", "Cadera", "Espalda Alta", "Espalda Baja (Lumbar)", "Hernia Discal",
    "Generalizar a Parte Inferior", "Rodilla", "Tobillo", "Pie", "Desgarre Muscular",
]

CASOS_AUDITORIA_BASE = [
    {
        "id": 1, "desc": "Adulto sin restricciones, pérdida de grasa",
        "perfil": {"sexo": "Hombre", "edad": 28, "peso": 80.0, "altura": 176.0, "grasa_corporal": None, "actividad": "Moderado", "condicion_especial": "Ninguna", "tiempo_gym": 60, "dias_gym": 4, "experiencia": "Intermedio", "lugar": "Gimnasio", "objetivo": "Pérdida de grasa", "comidas": 4, "preferencia_dieta": "Omnívoro (Come de todo)", "lesiones": [], "tipo_restriccion_lesion": "USUARIO", "alergias": [], "calibracion_activa": False},
    },
    {
        "id": 2, "desc": "Adulto que busca aumentar músculo",
        "perfil": {"sexo": "Hombre", "edad": 24, "peso": 72.0, "altura": 175.0, "grasa_corporal": None, "actividad": "Moderado", "condicion_especial": "Ninguna", "tiempo_gym": 60, "dias_gym": 5, "experiencia": "Avanzado", "lugar": "Gimnasio", "objetivo": "Aumento de masa muscular", "comidas": 5, "preferencia_dieta": "Omnívoro (Come de todo)", "lesiones": [], "tipo_restriccion_lesion": "USUARIO", "alergias": [], "calibracion_activa": False},
    },
    {
        "id": 3, "desc": "Usuario con objetivo de mantenimiento",
        "perfil": {"sexo": "Mujer", "edad": 32, "peso": 62.0, "altura": 165.0, "grasa_corporal": None, "actividad": "Ligero", "condicion_especial": "Ninguna", "tiempo_gym": 45, "dias_gym": 3, "experiencia": "Intermedio", "lugar": "Casa con equipo", "objetivo": "Mantenimiento", "comidas": 3, "preferencia_dieta": "Omnívoro (Come de todo)", "lesiones": [], "tipo_restriccion_lesion": "USUARIO", "alergias": [], "calibracion_activa": False},
    },
    {
        "id": 4, "desc": "Usuario con bajo peso solicitando déficit",
        "perfil": {"sexo": "Mujer", "edad": 22, "peso": 44.0, "altura": 165.0, "grasa_corporal": None, "actividad": "Ligero", "condicion_especial": "Ninguna", "tiempo_gym": 45, "dias_gym": 3, "experiencia": "Principiante", "lugar": "Casa sin equipo", "objetivo": "Pérdida de grasa", "comidas": 3, "preferencia_dieta": "Omnívoro (Come de todo)", "lesiones": [], "tipo_restriccion_lesion": "USUARIO", "alergias": [], "calibracion_activa": False},
    },
    {
        "id": 5, "desc": "Usuario menor de 19 años (17 años)",
        "perfil": {"sexo": "Hombre", "edad": 17, "peso": 65.0, "altura": 172.0, "grasa_corporal": None, "actividad": "Moderado", "condicion_especial": "Ninguna", "tiempo_gym": 60, "dias_gym": 4, "experiencia": "Principiante", "lugar": "Gimnasio", "objetivo": "Mantenimiento", "comidas": 3, "preferencia_dieta": "Omnívoro (Come de todo)", "lesiones": [], "tipo_restriccion_lesion": "USUARIO", "alergias": [], "calibracion_activa": False},
    },
    {
        "id": 6, "desc": "Alergia a cacahuate y lácteos/suero (derivados)",
        "perfil": {"sexo": "Hombre", "edad": 30, "peso": 75.0, "altura": 174.0, "grasa_corporal": None, "actividad": "Moderado", "condicion_especial": "Ninguna", "tiempo_gym": 60, "dias_gym": 4, "experiencia": "Intermedio", "lugar": "Gimnasio", "objetivo": "Mantenimiento", "comidas": 3, "preferencia_dieta": "Omnívoro (Come de todo)", "lesiones": [], "tipo_restriccion_lesion": "USUARIO", "alergias": ["Cacahuate", "Lácteos"], "calibracion_activa": False},
    },
    {
        "id": 7, "desc": "Usuario vegano estricto",
        "perfil": {"sexo": "Mujer", "edad": 27, "peso": 60.0, "altura": 164.0, "grasa_corporal": None, "actividad": "Moderado", "condicion_especial": "Ninguna", "tiempo_gym": 60, "dias_gym": 4, "experiencia": "Intermedio", "lugar": "Casa con equipo", "objetivo": "Mantenimiento", "comidas": 3, "preferencia_dieta": "Vegano (100% plantas)", "lesiones": [], "tipo_restriccion_lesion": "USUARIO", "alergias": [], "calibracion_activa": False},
    },
    {
        "id": 8, "desc": "Usuario entrenando en casa sin equipo",
        "perfil": {"sexo": "Hombre", "edad": 29, "peso": 74.0, "altura": 173.0, "grasa_corporal": None, "actividad": "Ligero", "condicion_especial": "Ninguna", "tiempo_gym": 45, "dias_gym": 3, "experiencia": "Principiante", "lugar": "Casa sin equipo", "objetivo": "Pérdida de grasa", "comidas": 3, "preferencia_dieta": "Omnívoro (Come de todo)", "lesiones": [], "tipo_restriccion_lesion": "USUARIO", "alergias": [], "calibracion_activa": False},
    },
    {
        "id": 9, "desc": "Lesión lumbar y rodilla activa",
        "perfil": {"sexo": "Hombre", "edad": 35, "peso": 82.0, "altura": 178.0, "grasa_corporal": None, "actividad": "Moderado", "condicion_especial": "Ninguna", "tiempo_gym": 60, "dias_gym": 4, "experiencia": "Avanzado", "lugar": "Gimnasio", "objetivo": "Mantenimiento", "comidas": 4, "preferencia_dieta": "Omnívoro (Come de todo)", "lesiones": ["Espalda Baja (Lumbar)", "Rodilla"], "tipo_restriccion_lesion": "USUARIO", "alergias": [], "calibracion_activa": False},
    },
    {
        "id": 10, "desc": "Catálogo insuficiente (sin fuentes de grasa seguras)",
        "perfil": {"sexo": "Hombre", "edad": 25, "peso": 75.0, "altura": 175.0, "grasa_corporal": None, "actividad": "Moderado", "condicion_especial": "Ninguna", "tiempo_gym": 60, "dias_gym": 3, "experiencia": "Intermedio", "lugar": "Gimnasio", "objetivo": "Mantenimiento", "comidas": 3, "preferencia_dieta": "Vegano (100% plantas)", "lesiones": [], "tipo_restriccion_lesion": "USUARIO", "alergias": ["Soya", "Trigo", "Gluten", "Cacahuate", "Frutos Secos", "Sésamo", "Aguacate", "Oliva", "Chía", "Calabaza"], "calibracion_activa": False},
    },
    {
        "id": 11, "desc": "Peso o altura igual a cero (datos inválidos)",
        "perfil": {"sexo": "Hombre", "edad": 25, "peso": 0.0, "altura": 0.0, "grasa_corporal": None, "actividad": "Moderado", "condicion_especial": "Ninguna", "tiempo_gym": 60, "dias_gym": 3, "experiencia": "Principiante", "lugar": "Gimnasio", "objetivo": "Mantenimiento", "comidas": 3, "preferencia_dieta": "Omnívoro (Come de todo)", "lesiones": [], "tipo_restriccion_lesion": "USUARIO", "alergias": [], "calibracion_activa": False},
    },
    {
        "id": 12, "desc": "Condición renal (Detención obligatoria)",
        "perfil": {"sexo": "Mujer", "edad": 40, "peso": 68.0, "altura": 162.0, "grasa_corporal": None, "actividad": "Ligero", "condicion_especial": "Enfermedad Renal", "tiempo_gym": 45, "dias_gym": 3, "experiencia": "Principiante", "lugar": "Casa sin equipo", "objetivo": "Pérdida de grasa", "comidas": 3, "preferencia_dieta": "Omnívoro (Come de todo)", "lesiones": [], "tipo_restriccion_lesion": "USUARIO", "alergias": [], "calibracion_activa": False},
    },
    {
        "id": 13, "desc": "No convergencia (meta inalcanzable con porciones máx)",
        "perfil": {"sexo": "Hombre", "edad": 24, "peso": 108.0, "altura": 198.0, "grasa_corporal": None, "actividad": "Alto", "condicion_especial": "Ninguna", "tiempo_gym": 90, "dias_gym": 6, "experiencia": "Avanzado", "lugar": "Gimnasio", "objetivo": "Aumento de masa muscular", "comidas": 3, "preferencia_dieta": "Vegano (100% plantas)", "lesiones": [], "tipo_restriccion_lesion": "USUARIO", "alergias": ["Soya", "Gluten", "Trigo", "Frutos Secos", "Cacahuate", "Guisante", "Garbanzos", "Frijoles"], "calibracion_activa": False},
    },
]


# ==============================================================================
# ESTADO INICIAL Y PRECARGA DE CASOS EN EL FORMULARIO
# ==============================================================================
#
VALORES_DEFECTO = {
    "f_sexo": "Hombre",
    "f_edad": 25,
    "f_peso": 75.0,
    "f_altura": 170.0,
    "f_grasa": 0.0,
    
    #el porcentaje de grasa sirve para que un IMC alto no sea especificamente alguien obeso.
    #Si tiene poco porcentaje de grasa quiere decir que tiene alta musculadora.
    #Esto servira para dar partida real de como se encuentra el usuario.
    
    "f_actividad": "Moderado",
    
    #actividad física (PAL / Factor de Actividad) estandarizados en los informes de
    #requerimientos energéticos humanos de FAO / OMS / UNU (factores convencionales
    #de 1.20 a 1.725).
    
    "f_condicion": "Ninguna",
    "f_dias_gym": 4,
    
    #posicionamiento sobre prescripción de entrenamiento de resistencia del ACSM (2026)
    #estructura la dosificación según frecuencia semanal (mínimo 2 días/semana), nivel de experiencia
    #y disponibilidad de equipamiento.
    
    "f_tiempo_gym": 60,
    "f_experiencia": "Intermedio",
    "f_lugar": "Gimnasio",
    "f_objetivo": "Mantenimiento",
    "f_comidas": 3,
    "f_dieta": "Omnívoro (Come de todo)",
    "f_alergias": [],
    "f_lesiones": [],
    "f_tipo_lesion": "USUARIO",
    
    #Calibración opcional Basado en el modelo dinámico de balance energético del NIDDK
    #Si el usuario ya lleva semanas registrando su ingesta calórica y su cambio de peso 
    #en 2 semanas, permite activar la calibración real.
    
    "f_calibracion": False,
    "f_ingesta_prev": 2200.0,
    "f_cambio_peso": 0.0,
}
# revisa si cada campo, ya existe en memoria en caso de que no, le asigna su valor por defecto.
for clave, valor in VALORES_DEFECTO.items():
    if clave not in st.session_state: # diccionario de memoria persistente mientra la pestaña este abierta
        st.session_state[clave] = valor

# seleccion de uno de los casos ya precargados.
def precargar_caso_en_formulario():
    seleccion = st.session_state.get("selector_caso_rapido", "Personalizado (Manual)")
    if seleccion == "Personalizado (Manual)":
        return
    caso_id = int(seleccion.split(":")[0].replace("Caso ", "").strip())
    caso = next((c for c in CASOS_AUDITORIA_BASE if c["id"] == caso_id), None)
    if not caso:
        return
    p = caso["perfil"]
    st.session_state["f_sexo"] = p["sexo"]
    st.session_state["f_edad"] = int(p["edad"])
    st.session_state["f_peso"] = float(p["peso"])
    st.session_state["f_altura"] = float(p["altura"])
    st.session_state["f_grasa"] = float(p.get("grasa_corporal") or 0.0)
    st.session_state["f_actividad"] = p["actividad"]
    st.session_state["f_condicion"] = p["condicion_especial"]
    st.session_state["f_dias_gym"] = int(p["dias_gym"])
    st.session_state["f_tiempo_gym"] = int(p["tiempo_gym"])
    st.session_state["f_experiencia"] = p["experiencia"]
    st.session_state["f_lugar"] = p["lugar"]
    st.session_state["f_objetivo"] = p["objetivo"]
    st.session_state["f_comidas"] = int(p["comidas"])
    st.session_state["f_dieta"] = p["preferencia_dieta"]
    st.session_state["f_alergias"] = [a for a in p.get("alergias", []) if a in OPCIONES_ALERGIAS]
    st.session_state["f_lesiones"] = [l for l in p.get("lesiones", []) if l in OPCIONES_LESIONES]
    st.session_state["f_tipo_lesion"] = p.get("tipo_restriccion_lesion", "USUARIO")
    st.session_state["f_calibracion"] = bool(p.get("calibracion_activa", False))


def ejecutar_suite_pruebas(lista_casos, catalogo_alimentos, catalogo_ejercicios, barra_progreso):
    filas = []
    total = len(lista_casos)
    for idx, caso in enumerate(lista_casos):
        p = caso["perfil"]
        inf_nut = ejecutar_motor_inferencia_nutricional(p)
        est_nut = inf_nut["estado"]

        if est_nut == "DERIVACION":
            filas.append({
                "Caso": caso["id"],
                "Descripción": caso["desc"],
                "Estado Global": "DERIVACION",
                "Estado Rutina": "Suspendida",
                "Meta Kcal": "N/A (Detenido)",
                "Resultado GA": "No ejecutado (Seguridad)",
                "Criterios": "-",
                "Err Abs Kcal": "-",
                "Err Kcal (%)": "-",
                "Alimentos": "-",
                "Tiempo (s)": "0.00s",
            })
        else:
            metas_c = inf_nut["metas"]
            bio_c = ejecutar_motor_biomecanico(p, catalogo_ejercicios, est_nut)
            est_bio = bio_c["estado_rutina"]
            est_global = "PRECAUCION" if "PRECAUCION" in [est_nut, est_bio] else "NORMAL"

            res_estados = [v["estado"] for v in bio_c["volumen_semanal_real"].values()]
            n_abst = res_estados.count("ABSTENCION_POR_SEGURIDAD")
            n_adap = res_estados.count("SUSTITUCION_VALIDADA") + res_estados.count("REQUIERE_EVALUACION")
            resumen_bio = "7/7 Validados" if (n_abst == 0 and n_adap == 0) else f"{n_adap} Adapt / {n_abst} Abst"

            ga_c = ejecutar_algoritmo_genetico_auditado(
                metas_c, catalogo_alimentos, p, generaciones=160, tam_poblacion=70, num_menus=1
            )
            if ga_c["estado_solucion"] == "CATALOGO_INSUFICIENTE":
                filas.append({
                    "Caso": caso["id"],
                    "Descripción": caso["desc"],
                    "Estado Global": est_global,
                    "Estado Rutina": resumen_bio,
                    "Meta Kcal": metas_c["calorias"],
                    "Resultado GA": "CATÁLOGO INSUFICIENTE",
                    "Criterios": "0/9",
                    "Err Abs Kcal": "-",
                    "Err Kcal (%)": "-",
                    "Alimentos": "0",
                    "Tiempo (s)": "<0.01s",
                })
            else:
                n_crit_ok = sum(1 for v in ga_c["criterios_individuales"].values() if v)
                n_alim_activos = sum(1 for g in ga_c["individuo_gramos"] if g > 0)
                err_abs = abs(metas_c["calorias"] - ga_c["totales"]["calorias"])
                filas.append({
                    "Caso": caso["id"],
                    "Descripción": caso["desc"],
                    "Estado Global": est_global,
                    "Estado Rutina": resumen_bio,
                    "Meta Kcal": metas_c["calorias"],
                    "Resultado GA": "CUMPLE CRITERIOS" if ga_c["cumple_todos_criterios"] else "NO CUMPLE (RECHAZADO)",
                    "Criterios": f"{n_crit_ok}/9",
                    "Err Abs Kcal": f"{err_abs:.1f} kcal",
                    "Err Kcal (%)": f"{ga_c['errores_pct']['calorias_pct']:.2f}%",
                    "Alimentos": f"{n_alim_activos} ({len(ga_c['categorias_presentes'])} cat)",
                    "Tiempo (s)": f"{ga_c['tiempo_ejecucion_seg']:.2f}s",
                })

        barra_progreso.progress((idx + 1) / total, text=f"Evaluando Caso {caso['id']} de {total}: {caso['desc']}")

    return pd.DataFrame(filas)


# ==============================================================================
# INTERFAZ PRINCIPAL
# ==============================================================================

st.title("Sistema Experto Híbrido: Nutrición y Entrenamiento")
st.caption("Motor clínico basado en evidencia (Mifflin-St Jeor, ISSN, ACSM, FDA/NOM) + Algoritmo Memético de optimización alimentaria.")

# --- BARRA LATERAL ---
with st.sidebar:
    
    st.divider()
    st.header("2. Precargar Caso de Prueba")
    etiquetas_casos = ["Personalizado (Manual)"] + [f"Caso {c['id']}: {c['desc']}" for c in CASOS_AUDITORIA_BASE]
    st.selectbox(
        "Cargar perfil en el formulario:",
        etiquetas_casos,
        key="selector_caso_rapido",
        on_change=precargar_caso_en_formulario,
    )

    st.divider()
    st.header("3. Perfil Clínico y Biométrico")
    sexo = st.selectbox("Sexo (Ecuación Mifflin-St Jeor)", ["Hombre", "Mujer"], key="f_sexo")
    edad = st.slider("Edad (años)", 15, 85, key="f_edad")
    peso = st.number_input("Peso (kg)", min_value=0.0, max_value=300.0, step=0.5, key="f_peso")
    altura = st.number_input("Altura (cm)", min_value=0.0, max_value=250.0, step=1.0, key="f_altura")
    grasa_corp = st.number_input("% Grasa (0 si desconoce)", min_value=0.0, max_value=60.0, step=0.5, key="f_grasa")
    actividad = st.selectbox("Actividad Global", OPCIONES_ACTIVIDAD, key="f_actividad")
    condicion = st.selectbox("Condición Clínica", OPCIONES_CONDICION, key="f_condicion")

    st.divider()
    st.header("4. Entrenamiento y Dieta")
    dias_gym = st.slider("Días por semana", 2, 6, key="f_dias_gym")
    tiempo_gym = st.selectbox("Minutos por sesión", [30, 45, 60, 90], key="f_tiempo_gym")
    experiencia = st.selectbox("Experiencia", OPCIONES_EXPERIENCIA, key="f_experiencia")
    lugar = st.selectbox("Lugar de entrenamiento", OPCIONES_LUGAR, key="f_lugar")
    objetivo = st.selectbox("Objetivo", OPCIONES_OBJETIVO, key="f_objetivo")
    comidas = st.selectbox("Comidas al día", [3, 4, 5], key="f_comidas")
    dieta_pref = st.selectbox("Estilo de dieta", OPCIONES_DIETA, key="f_dieta")
    alergias = st.multiselect("Alergias alimentarias (lista regulada)", OPCIONES_ALERGIAS, key="f_alergias")
    lesiones = st.multiselect("Lesiones o molestias", OPCIONES_LESIONES, key="f_lesiones")
    tipo_lesion = st.radio("Origen de la restricción", ["USUARIO", "MEDICA"], key="f_tipo_lesion") if lesiones else "USUARIO"

    calibracion_activa = st.checkbox("Calibración empírica (seguimiento 2 sem)", key="f_calibracion")
    ingesta_previa = 2200.0
    cambio_peso = 0.0
    if calibracion_activa:
        ingesta_previa = st.number_input("Kcal consumidas/día", min_value=800.0, max_value=6000.0, step=50.0, key="f_ingesta_prev")
        cambio_peso = st.number_input("Cambio de peso en 2 sem (kg)", min_value=-10.0, max_value=10.0, step=0.1, key="f_cambio_peso")

    ejecutar_plan = st.button("Generar Plan Personalizado", type="primary", use_container_width=True)

# --- CARGA EXCLUSIVA DE CATÁLOGOS INTERNOS ---
try:
    df_alim = cargar_csv_interno("Catalogo_Alimentos_.csv", COLUMNAS_ALIMENTOS)
    df_ejer = cargar_csv_interno("Catalogo_Ejercicios_.csv", COLUMNAS_EJERCICIOS)
    catalogo_alimentos, catalogo_ejercicios = procesar_catalogos(df_alim, df_ejer)
    st.sidebar.caption(
        f"Base interna verificada: {len(catalogo_alimentos)} alimentos | {len(catalogo_ejercicios)} patrones"
    )
except Exception as e:  # noqa: BLE001
    st.error(f"Error de integridad en los catálogos internos: {e}")
    st.stop()

# --- EJECUCIÓN DEL PERFIL INDIVIDUAL ---
# carga todas las respuesta seleccionadas en un diccionario
if ejecutar_plan:
    perfil_actual = {
        "sexo": sexo,
        "edad": edad,
        "peso": peso,
        "altura": altura,
        "grasa_corporal": grasa_corp if grasa_corp > 0 else None,
        "actividad": actividad,
        "condicion_especial": condicion,
        "tiempo_gym": tiempo_gym,
        "dias_gym": dias_gym,
        "experiencia": experiencia,
        "lugar": lugar,
        "objetivo": objetivo,
        "comidas": comidas,
        "preferencia_dieta": dieta_pref,
        "lesiones": lesiones,
        "tipo_restriccion_lesion": tipo_lesion,
        "alergias": alergias,
        "calibracion_activa": calibracion_activa,
        "ingesta_previa_kcal": ingesta_previa,
        "cambio_peso_2sem_kg": cambio_peso,
    }
    
    """
    valida edad, peso, altura, condiciones medicas, imc, tmb, calorias,
    y macronutrientes, devolviendo un estado normal
    """
    res_nut = ejecutar_motor_inferencia_nutricional(perfil_actual)
    estado = res_nut["estado"]
    plan_bio = None
    res_ga = None
    # si detecto un riesgo clinico, edad, bajo peso, se corta el plan.
    if estado != "DERIVACION":
        # contruye el calendario semanal adaptado al equipo y lesiones
        plan_bio = ejecutar_motor_biomecanico(perfil_actual, catalogo_ejercicios, estado)
        with st.spinner("Ejecutando Algoritmo Memético y generando 3 menús rotativos..."):
            res_ga = ejecutar_algoritmo_genetico_auditado(res_nut["metas"], catalogo_alimentos, perfil_actual, num_menus=3)
    # tiene 4 piezas, perfil, res_nut, plan_bio, res_ga
    st.session_state["ultimo_resultado"] = {
        "perfil": perfil_actual,
        "res_nut": res_nut,
        "plan_bio": plan_bio,
        "res_ga": res_ga,
    }

# --- PESTAÑAS PRINCIPALES ---
# lee resultado_guardado  y traduce los diccionarios de motor experto en componentes visuales.
tab_dieta, tab_rutina, tab_graficas, tab_traza, tab_suite = st.tabs([
    "Menús Rotativos",
    "Calendario de Entrenamiento",
    "Gráficas de Precisión",
    "Auditoría y Reglas",
    "Suite de Pruebas (Auditoría)",
])

resultado_guardado = st.session_state.get("ultimo_resultado")

#pestaña 1: menus rotativos. muestra baner de color segun el estado 
#rojo = derivacion, amarillo = precaucion, verde = normal.

with tab_dieta:
    if not resultado_guardado:
        st.info("Configura un perfil o precarga un caso en la barra lateral y haz clic en **Generar Plan Personalizado**.")
    else:
        res_nut = resultado_guardado["res_nut"]
        res_ga = resultado_guardado["res_ga"]
        estado = res_nut["estado"]

        if estado == "DERIVACION":
            st.error(f"ESTADO: DERIVACIÓN CLÍNICA — {res_nut['motivo']}")
            for alerta in res_nut["alertas"]:
                st.warning(alerta)
            st.caption("Ejecución detenida por seguridad: no se emiten prescripciones automáticas.")
        else:
            if estado == "PRECAUCION":
                st.warning("ESTADO: PRECAUCIÓN — Revisa las notas clínicas antes de iniciar.")
                for alerta in res_nut["alertas"]:
                    st.info(alerta)
            else:
                st.success("ESTADO: NORMAL — Perfil dentro de los rangos validados.")
            # tarjetas de resumen
            metas = res_nut["metas"]
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Calorías Meta", f"{metas['calorias']} kcal")
            k2.metric("Proteína", f"{metas['proteina']} g")
            k3.metric("Grasa", f"{metas['grasa']} g")
            k4.metric("Carbohidratos", f"{metas['carbs']} g")
            k5.metric("Fibra Mínima", f"{metas['fibra_min']} g")

            if res_ga["estado_solucion"] == "CATALOGO_INSUFICIENTE":
                st.error(res_ga["mensaje"])
            else:
                st.caption(
                    f"Validación: {res_ga['estado_solucion']} | Tiempo: {res_ga['tiempo_ejecucion_seg']} s | "
                    f"Alimentos distintos en la semana: {res_ga['alimentos_unicos_semana']}"
                )
                for menu in res_ga["menus_rotativos"]:
                    tot_m = menu["totales"]
                    err_m = menu["errores_pct"]
                    titulo = (
                        f"{menu['titulo_opcion']} — {round(tot_m['calorias'])}/{metas['calorias']} kcal "
                        f"(Desv: {err_m['calorias_pct']:.1f}%)"
                    )
                    with st.expander(titulo, expanded=True):
                        for tiempo, info in menu["distribucion_comidas"].items():
                            st.markdown(
                                f"**{tiempo}** — Meta: ~{info['calorias_meta']} kcal | "
                                f"Asignado: {round(info['calorias_actual'])} kcal | "
                                f"Prot: {round(info['proteina_actual'], 1)} g | Fibra: {round(info['fibra_actual'], 1)} g"
                            )
                            st.dataframe(pd.DataFrame(info["items"]), use_container_width=True, hide_index=True)

# pestaña 2: calendario de entrenamiento. 

with tab_rutina:
    if not resultado_guardado:
        st.info("Genera un plan personalizado desde la barra lateral para ver el calendario semanal.")
    elif resultado_guardado["res_nut"]["estado"] == "DERIVACION":
        st.error("Rutina suspendida por estado de DERIVACIÓN clínica.")
    else:
        plan_bio = resultado_guardado["plan_bio"] 
        st.subheader(plan_bio["esquema"])
        st.caption(f"Estado biomecánico: {plan_bio['estado_rutina']}")
        # reoccre dia por dia L-D. Los dias de entrenamiento abrenuna tabla con ejercicio
        # series, repeticiones  estado de seguridad. 
        for dia, info in plan_bio["calendario_semanal"].items():
            if info["ejercicios"]:
                with st.expander(f"{dia}: {info['sesion']} (~{info['duracion_min']} min)", expanded=True):
                    st.dataframe(pd.DataFrame(info["ejercicios"]), use_container_width=True, hide_index=True)
            else:
                st.caption(f"{dia}: {info['sesion']}") # dias de descanso

        st.subheader("Volumen Semanal Real por Patrón Muscular")
        df_vol = pd.DataFrame([
            {
                "Patrón Muscular": pat.replace("_", " ").title(),
                "Series Reales / Sem": vol["series_reales"],
                "Frecuencia Real": f"{vol['frecuencia_real']}x",
                "Estado de Seguridad": vol["estado"],
            }
            for pat, vol in plan_bio["volumen_semanal_real"].items()
        ])
        st.dataframe(df_vol, use_container_width=True, hide_index=True)

# pestaña 3. grafica
with tab_graficas:
    if not resultado_guardado or resultado_guardado["res_nut"]["estado"] == "DERIVACION":
        st.info("Las gráficas se muestran cuando existe un plan activo en estado NORMAL o PRECAUCIÓN.")
    else:
        res_ga = resultado_guardado["res_ga"]
        metas = resultado_guardado["res_nut"]["metas"]
        if res_ga["estado_solucion"] == "CATALOGO_INSUFICIENTE":
            st.warning("No se generaron gráficas porque el catálogo filtrado fue insuficiente.")
        else:
            col_g1, col_g2 = st.columns(2)

            with col_g1:
                tot = res_ga["totales"]
                fig_macros = go.Figure(data=[ # libreria Plotly
                    # comparativa entre metas vs menu a
                    go.Bar(
                        name="Meta / Umbral",
                        x=["Proteína (g)", "Grasa (g)", "Carbohidratos (g)", "Fibra Mín (g)"],
                        y=[metas["proteina"], metas["grasa"], metas["carbs"], metas["fibra_min"]],
                        marker_color="#1f77b4",
                    ),
                    go.Bar(
                        name="Menú Opción A",
                        x=["Proteína (g)", "Grasa (g)", "Carbohidratos (g)", "Fibra Mín (g)"],
                        y=[round(tot["proteina"], 1), round(tot["grasa"], 1), round(tot["carbs"], 1), round(tot["fibra"], 1)],
                        marker_color="#2ca02c",
                    ),
                ])
                fig_macros.update_layout(barmode="group", title="Adecuación de Macronutrientes y Fibra (Opción A)")
                st.plotly_chart(fig_macros, use_container_width=True)

            with col_g2:
                # barra de calorias meta vs asignadas por comida
                dist = res_ga["distribucion_comidas"]
                nombres_t = list(dist.keys())
                fig_comidas = go.Figure(data=[
                    go.Bar(name="Meta Calórica", x=nombres_t, y=[dist[t]["calorias_meta"] for t in nombres_t], marker_color="#ff7f0e"),
                    go.Bar(name="Asignado", x=nombres_t, y=[round(dist[t]["calorias_actual"]) for t in nombres_t], marker_color="#17becf"),
                ])
                fig_comidas.update_layout(barmode="group", title="Balance Energético por Tiempo de Comida")
                st.plotly_chart(fig_comidas, use_container_width=True)

            # curva de convergencia, para mostrar visualmente como bajo el error
            if res_ga.get("historial_fitness"):
                fig_conv = go.Figure()
                fig_conv.add_trace(go.Scatter(
                    x=list(range(1, len(res_ga["historial_fitness"]) + 1)),
                    y=res_ga["historial_fitness"],
                    mode="lines",
                    name="Mejor Fitness",
                    line={"color": "#636efa", "width": 2.5},
                ))
                fig_conv.update_layout(
                    title="Convergencia del Algoritmo Genético (Menú Opción A)",
                    xaxis_title="Generación",
                    yaxis_title="Error Compuesto (Fitness)",
                )
                st.plotly_chart(fig_conv, use_container_width=True)
# pestaña 4, auditoria y reglas.
with tab_traza:
    if not resultado_guardado:
        st.info("Genera un plan para consultar la trazabilidad de reglas y criterios obligatorios.")
    else:
        res_nut = resultado_guardado["res_nut"]
        plan_bio = resultado_guardado["plan_bio"]
        res_ga = resultado_guardado["res_ga"]

        st.subheader("Trazabilidad de Reglas Activadas")
        # concatena la lista de reglas activadas. y contruye una tabla con el estado "aprobado o no cumplido" de los 9 criterios
        reglas = list(res_nut["reglas"]) + (plan_bio["reglas"] if plan_bio else []) 
        for r in reglas:
            st.write(f"- {r}")

        if res_ga and res_ga.get("criterios_individuales"):
            st.subheader("Verificación Individual de los 9 Criterios Obligatorios")
            df_crit = pd.DataFrame([
                {"Criterio": k, "Estado": "Aprobado" if v else "No cumplido"}
                for k, v in res_ga["criterios_individuales"].items()
            ])
            st.dataframe(df_crit, use_container_width=True, hide_index=True)

# ==============================================================================
# PESTAÑA 5: SUITE DE PRUEBAS (EJECUCIÓN, CARGA DE JSON Y DESCARGA CSV/EXCEL)
# ==============================================================================

with tab_suite:
    st.subheader("Suite Automatizada de Casos de Prueba (Auditoría)")
    st.write(
        "Ejecuta los **13 casos de prueba de estrés** (perfiles normales, derivaciones clínicas, alergias, "
        "lesiones, catálogo insuficiente y no convergencia) o carga tu propio archivo `.json` de casos."
    )

    col_s1, col_s2 = st.columns([2, 1])
    with col_s1:
        archivo_casos_json = st.file_uploader(
            "Opcional: Cargar archivo personalizado de casos de prueba (.json)",
            type=["json"],
            key="uploader_casos_json",
        )
    with col_s2:
        plantilla_json = json.dumps(CASOS_AUDITORIA_BASE, ensure_ascii=False, indent=2)
        st.download_button(
            label="Descargar plantilla JSON (13 casos)",
            data=plantilla_json.encode("utf-8"),
            file_name="casos_prueba_auditoria.json",
            mime="application/json",
            use_container_width=True,
        )

    casos_a_ejecutar = CASOS_AUDITORIA_BASE
    if archivo_casos_json is not None:
        try:
            casos_cargados = json.load(archivo_casos_json)
            if isinstance(casos_cargados, list) and all("id" in c and "desc" in c and "perfil" in c for c in casos_cargados):
                casos_a_ejecutar = casos_cargados
                st.success(f"Se cargaron {len(casos_a_ejecutar)} casos personalizados desde el archivo JSON.")
            else:
                st.error("El archivo JSON debe ser una lista de objetos con las claves 'id', 'desc' y 'perfil'.")
        except Exception as e:  # noqa: BLE001
            st.error(f"Error al leer el JSON de casos de prueba: {e}")

    if st.button(f"Ejecutar Suite de {len(casos_a_ejecutar)} Casos de Prueba", type="primary"):
        barra = st.progress(0.0, text="Iniciando batería de pruebas...")
        df_rep = ejecutar_suite_pruebas(casos_a_ejecutar, catalogo_alimentos, catalogo_ejercicios, barra)
        barra.empty()
        st.session_state["df_reporte_suite"] = df_rep

    if "df_reporte_suite" in st.session_state:
        df_rep = st.session_state["df_reporte_suite"]

        total_c = len(df_rep)
        n_ok = int((df_rep["Resultado GA"] == "CUMPLE CRITERIOS").sum())
        n_deriv = int((df_rep["Estado Global"] == "DERIVACION").sum())
        n_rech = int(df_rep["Resultado GA"].isin(["CATÁLOGO INSUFICIENTE", "NO CUMPLE (RECHAZADO)"]).sum())

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total de Casos", total_c)
        m2.metric("Aprobados (9/9 Criterios)", n_ok)
        m3.metric("Derivaciones Bloqueadas", n_deriv)
        m4.metric("Inviables / No Convergencia", n_rech)

        st.dataframe(df_rep, use_container_width=True, hide_index=True)

        col_d1, col_d2 = st.columns(2)
        with col_d1:
            csv_bytes = df_rep.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="Descargar Reporte en CSV",
                data=csv_bytes,
                file_name="reporte_auditoria_13_casos.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with col_d2:
            try:
                buffer_xlsx = io.BytesIO()
                with pd.ExcelWriter(buffer_xlsx, engine="openpyxl") as writer:
                    df_rep.to_excel(writer, index=False, sheet_name="Auditoria_Casos")
                st.download_button(
                    label="Descargar Reporte en Excel (.xlsx)",
                    data=buffer_xlsx.getvalue(),
                    file_name="reporte_auditoria_13_casos.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )
            except ImportError:
                st.info("Para habilitar la descarga en Excel (.xlsx), instala `pip install openpyxl`.")