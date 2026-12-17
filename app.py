import json
import logging
import os
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI, RateLimitError
from pydantic import BaseModel, Field, ValidationError

paquete = joblib.load(Path(__file__).parent / "modelo_co2.joblib")
modelo, variables, rangos = paquete["modelo"], paquete["variables"], paquete["rangos"]

DOCS = os.getenv("DOCS_ACTIVAS", "true").lower() == "true"
app = FastAPI(
    title="API de emisiones de CO2",
    docs_url="/docs" if DOCS else None,
    redoc_url=None,
    openapi_url="/openapi.json" if DOCS else None,
)

# CORS: qué sitios web pueden llamar la API desde el navegador.
# En Render defina ORIGENES con la dirección de su sitio (sin "/" al final).
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("ORIGENES", "*").split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)


class Vehiculo(BaseModel):
    cilindraje_litros: float = Field(gt=0, examples=[2.0])
    cilindros: int = Field(gt=0, examples=[4])
    consumo_l_100km: float = Field(gt=0, examples=[7.0])


def estimar(v: Vehiculo) -> dict:
    datos = {
        "engine_size": v.cilindraje_litros,
        "cylinders": v.cilindros,
        "fuel_cons_comb": v.consumo_l_100km,
        "fuel_cons_comb_mpg": 282.48 / v.consumo_l_100km,
    }
    fuera = [c for c in variables if not rangos[c][0] <= datos[c] <= rangos[c][1]]
    co2 = modelo.predict(pd.DataFrame([datos])[variables])[0]
    return {"co2_g_km": round(float(co2), 1), "variables_fuera_de_rango": fuera}


def verificar_clave(x_api_key: str = Header(default="")):
    # Solo se exige si en el servidor existe la variable API_KEY
    clave = os.getenv("API_KEY")
    if clave and x_api_key != clave:
        raise HTTPException(status_code=401, detail="Clave no válida")


@app.get("/")
def inicio():
    return {"estado": "API en funcionamiento"}


# ---------------------------------------------------------------- Agente

MODELO_AGENTE = os.getenv("AGENTE_MODELO", "openai/gpt-oss-120b")
MAX_POR_MIN = int(os.getenv("AGENTE_MAX_POR_MIN", "20"))
MAX_POR_DIA = int(os.getenv("AGENTE_MAX_POR_DIA", "100"))
MAX_GLOBAL_DIA = int(os.getenv("AGENTE_MAX_GLOBAL_DIA", "300"))

INSTRUCCIONES_BASE = "Eres un asistente de Huella en Ruta. Responde en español, en texto plano y en pocas frases."

RUTA_SECRETA = Path("/etc/secrets/instrucciones.txt")


def instrucciones() -> str:
    # Las instrucciones completas viven en Render: variable INSTRUCCIONES o Secret File
    # llamado instrucciones.txt. Si no existen, se usa el texto base de arriba.
    texto = os.getenv("INSTRUCCIONES", "").strip()
    if texto:
        return texto
    try:
        texto = RUTA_SECRETA.read_text(encoding="utf-8").strip()
    except OSError:
        texto = ""
    return texto or INSTRUCCIONES_BASE


HERRAMIENTAS = [
    {
        "type": "function",
        "function": {
            "name": "estimar_emisiones",
            "description": "Estima los gramos de CO2 por km de un vehículo de combustión.",
            "parameters": {
                "type": "object",
                "properties": {
                    "cilindraje_litros": {"type": "number", "description": "Cilindraje en litros, por ejemplo 1.6"},
                    "cilindros": {"type": "integer", "description": "Número de cilindros"},
                    "consumo_l_100km": {"type": "number", "description": "Consumo combinado en L/100 km"},
                },
                "required": ["cilindraje_litros", "cilindros", "consumo_l_100km"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calcular_plan",
            "description": "Calcula la huella mensual y el efecto de un plan de reducción a partir de los g de CO2 por km.",
            "parameters": {
                "type": "object",
                "properties": {
                    "co2_g_km": {"type": "number", "description": "Resultado de estimar_emisiones"},
                    "km_dia": {"type": "number", "description": "Kilómetros por día, ida y vuelta"},
                    "dias_semana": {"type": "integer", "description": "Días de uso por semana (1 a 7)"},
                    "dias_sin_vehiculo": {"type": "integer", "description": "Días por semana que iría a pie o en bicicleta"},
                    "personas": {"type": "integer", "description": "Personas por vehículo en los demás días, incluido el usuario (1 a 5)"},
                },
                "required": ["co2_g_km", "km_dia", "dias_semana", "dias_sin_vehiculo", "personas"],
            },
        },
    },
]


def calcular_plan(co2_g_km, km_dia, dias_semana, dias_sin_vehiculo, personas) -> dict:
    if not (co2_g_km > 0 and km_dia > 0 and 1 <= dias_semana <= 7
            and 0 <= dias_sin_vehiculo <= dias_semana and 1 <= personas <= 5):
        return {"error": "Datos fuera de rango: días entre 1 y 7, días sin vehículo entre 0 y los días de uso, personas entre 1 y 5."}
    actual = co2_g_km * km_dia * dias_semana * 52 / 12 / 1000
    con_plan = actual * (dias_semana - dias_sin_vehiculo) / dias_semana / personas
    return {
        "kg_mes_actual": round(actual),
        "kg_ano_actual": round(actual * 12),
        "kg_mes_con_plan": round(con_plan),
        "kg_mes_menos": round(actual - con_plan),
        "supuestos": "recorridos iguales; los acompañantes dejan de usar otro vehículo; sin transporte público",
    }


def ejecutar_herramienta(nombre: str, argumentos: str) -> dict:
    try:
        args = json.loads(argumentos or "{}")
        if nombre == "estimar_emisiones":
            return estimar(Vehiculo(**args))
        if nombre == "calcular_plan":
            return calcular_plan(**args)
        return {"error": "Herramienta desconocida."}
    except (ValueError, TypeError, ValidationError):
        return {"error": "Argumentos no válidos. Verifique los datos e intente de nuevo."}


class Mensaje(BaseModel):
    rol: Literal["usuario", "agente"]
    contenido: str = Field(min_length=1, max_length=500)


class Conversacion(BaseModel):
    mensajes: list[Mensaje] = Field(min_length=1, max_length=12)


LIMITES = {
    "agente": (MAX_POR_MIN, MAX_POR_DIA, MAX_GLOBAL_DIA),
    "predecir": (int(os.getenv("PREDECIR_MAX_POR_MIN", "30")),
                 int(os.getenv("PREDECIR_MAX_POR_DIA", "500")),
                 int(os.getenv("PREDECIR_MAX_GLOBAL_DIA", "3000"))),
}
registros = {n: defaultdict(deque) for n in LIMITES}
contadores = {n: {"dia": "", "n": 0} for n in LIMITES}


def ip_cliente(request: Request) -> str:
    # Render agrega la IP real al final de X-Forwarded-For; las entradas anteriores
    # las puede escribir el visitante, por eso se usa la última.
    partes = [p.strip() for p in request.headers.get("x-forwarded-for", "").split(",") if p.strip()]
    if partes:
        return partes[-1]
    return request.client.host if request.client else "desconocida"


def limitar(request: Request, nombre: str):
    por_min, por_dia, por_dia_global = LIMITES[nombre]
    registro, cont = registros[nombre], contadores[nombre]
    ahora = time.time()
    hoy = time.strftime("%Y-%m-%d", time.gmtime(ahora))
    if cont["dia"] != hoy:
        cont.update(dia=hoy, n=0)
    if cont["n"] >= por_dia_global:
        raise HTTPException(429, "El servicio alcanzó su límite diario. Intente mañana.")
    cola = registro[ip_cliente(request)]
    while cola and ahora - cola[0] > 86400:
        cola.popleft()
    if len(cola) >= por_dia or sum(1 for t in cola if ahora - t < 60) >= por_min:
        raise HTTPException(429, "Demasiados mensajes. Espere un momento e intente de nuevo.")
    cola.append(ahora)
    cont["n"] += 1
    if len(registro) > 5000:
        for k in [k for k, v in registro.items() if not v or ahora - v[-1] > 86400]:
            del registro[k]


def limitar_predecir(request: Request):
    limitar(request, "predecir")


@app.post("/predecir", dependencies=[Depends(verificar_clave), Depends(limitar_predecir)])
def predecir(v: Vehiculo):
    return estimar(v)


@app.post("/agente")
def agente(c: Conversacion, request: Request):
    if os.getenv("AGENTE_ACTIVO", "true").lower() == "false":
        raise HTTPException(503, "El agente está temporalmente fuera de servicio.")
    clave = os.getenv("GROQ_API_KEY")
    if not clave:
        raise HTTPException(503, "El agente no está configurado.")
    if c.mensajes[-1].rol != "usuario":
        raise HTTPException(422, "El último mensaje debe ser del usuario.")
    limitar(request, "agente")

    cliente = OpenAI(api_key=clave, base_url="https://api.groq.com/openai/v1", timeout=30)
    mensajes = [{"role": "system", "content": instrucciones()}] + [
        {"role": "user" if m.rol == "usuario" else "assistant", "content": m.contenido}
        for m in c.mensajes
    ]
    extra = {"reasoning_effort": "low"} if "gpt-oss" in MODELO_AGENTE else {}
    try:
        for _ in range(5):
            r = cliente.chat.completions.create(
                model=MODELO_AGENTE, messages=mensajes, tools=HERRAMIENTAS,
                tool_choice="auto", max_completion_tokens=800, temperature=0.3,
                extra_body=extra)
            msg = r.choices[0].message
            if not msg.tool_calls:
                texto = (msg.content or "").strip()
                return {"respuesta": texto or "No pude generar una respuesta. Intente reformular la pregunta."}
            mensajes.append({
                "role": "assistant", "content": msg.content or "",
                "tool_calls": [{"id": t.id, "type": "function",
                                "function": {"name": t.function.name, "arguments": t.function.arguments}}
                               for t in msg.tool_calls]})
            for t in msg.tool_calls:
                mensajes.append({
                    "role": "tool", "tool_call_id": t.id, "name": t.function.name,
                    "content": json.dumps(ejecutar_herramienta(t.function.name, t.function.arguments),
                                          ensure_ascii=False)})
        return {"respuesta": "La consulta requirió demasiados pasos. Intente con una pregunta más simple."}
    except RateLimitError:
        raise HTTPException(503, "El agente está saturado. Intente de nuevo en unos minutos.")
    except Exception:
        logging.exception("Error al consultar el modelo del agente")
        raise HTTPException(502, "No fue posible consultar al agente. Intente de nuevo.")
