# Sistema Experto Híbrido: Nutrición y Entrenamiento

Aplicación web desarrollada en **Python** y **Streamlit** que combina un **Sistema Experto basado en reglas clínicas** (para seguridad, cálculo de metas y programación de entrenamientos) con un **Algoritmo Memético** (Algoritmo Genético + búsqueda local) para optimizar planes alimenticios rotativos multi-día.

## Características principales

* **Tamizaje clínico y máquina de estados (`NORMAL`, `PRECAUCION`, `DERIVACION`):** Detiene automáticamente prescripciones ante condiciones de riesgo (enfermedad renal, embarazo, lactancia, diabetes descontrolada, lesión aguda, edad fuera de 19 a 78 años o IMC fuera de rango seguro).
* **Motor nutricional basado en evidencia:** Cálculo de TMB (Mifflin-St Jeor, 1990), GET con factores PAL (FAO/OMS/UNU), macronutrientes deportivos (ISSN, National Academies) y límites de fibra, sodio y azúcar libre.
* **Motor biomecánico determinista:** Filtrado de ejercicios y alternativas seguras mediante teoría de conjuntos (`.isdisjoint()`), calendario semanal real de 2 a 6 días y conteo real de series semanales (ACSM).
* **Optimización alimentaria rotativa:** Filtro previo obligatorio de alérgenos y derivados (FDA / NOM-051), generación de 3 menús equivalentes rotativos (Opciones A, B y C) y verificación individual de 9 criterios obligatorios.
* **Suite de auditoría integrada:** Incluye 13 casos de prueba automatizados con exportación de reporte a CSV y Excel.

## Estructura del proyecto

```text
├── data/
│   ├── Catalogo_Alimentos_Mejorado-v2.csv   # 58 alimentos normalizados (por 100 g)
│   └── Catalogo_Ejercicios_Mejorado-v2.csv  # 63 ejercicios (7 patrones x 3 niveles x 3 equipos)
├── app.py                                   # Interfaz web y visualizaciones (Streamlit + Plotly)
├── motor_experto.py                         # Lógica clínica, biomecánica y Algoritmo Genético
├── requirements.txt                         # Dependencias de Python
└── README.md                                # Documentación del proyecto
```

## Requisitos previos

* **Python 3.10 o superior** (en Windows, marcar la opción *"Add python.exe to PATH"* durante la instalación).
* **Git** (opcional si descargas el proyecto como archivo `.zip`).

## Instalación y ejecución desde cero

### 1. Obtener el proyecto

Clona el repositorio desde una terminal:

```bash
git clone https://github.com/adnlegnd-web/FitnessInteligent.git
cd TU_REPOSITORIO
```

*(Alternativa: haz clic en **Code - Download ZIP** en GitHub, extrae la carpeta completa y abre esa carpeta en Visual Studio Code).*

### 2. Crear y activar el entorno virtual

**En Windows (PowerShell):**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

> **Nota para Windows:** Si PowerShell bloquea la activación por políticas de ejecución, corre primero:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
> Confirma con `S` y vuelve a ejecutar `.\venv\Scripts\Activate.ps1`.

**En macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Instalar dependencias

Con el entorno `(venv)` activo en la terminal, ejecuta:

```bash
pip install -r requirements.txt
```

### 4. Ejecutar la aplicación web

```bash
streamlit run app.py
```

El navegador se abrirá automáticamente en `http://localhost:8501`. Para detener la aplicación, presiona `Ctrl + C` en la terminal.

## Uso rápido

1. En la barra lateral puedes configurar manualmente un perfil o usar **Precargar Caso de Prueba** para cargar cualquiera de los 13 perfiles de auditoría.
2. Haz clic en **Generar Plan Personalizado** para consultar los menús rotativos, el calendario semanal de ejercicios, las gráficas interactivas y la trazabilidad de reglas.
3. Abre la pestaña **Suite de Pruebas (Auditoría)** para ejecutar los 13 casos en lote y descargar el reporte en `.csv` o `.xlsx`.

## Solución de problemas frecuentes

* **`python` no se reconoce en Windows:** Usa `py -m venv venv` en lugar de `python -m venv venv`.
* **`No se encontró el catálogo interno`:** Asegúrate de ejecutar `streamlit run app.py` directamente desde la carpeta raíz donde están `app.py` y la subcarpeta `data/`.

## Aviso académico

Este software es un sistema de apoyo y demostración académica basado en modelos predictivos poblacionales; no sustituye la valoración de un médico, nutriólogo o fisioterapeuta.