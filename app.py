import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

paquete = joblib.load(Path(__file__).parent / "modelo_co2.joblib")
modelo, variables, rangos = paquete["modelo"], paquete["variables"], paquete["rangos"]

app = FastAPI(title="API de emisiones de CO2")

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


def verificar_clave(x_api_key: str = Header(default="")):
    # Solo se exige si en el servidor existe la variable API_KEY
    clave = os.getenv("API_KEY")
    if clave and x_api_key != clave:
        raise HTTPException(status_code=401, detail="Clave no válida")


@app.get("/")
def inicio():
    return {"estado": "API en funcionamiento"}


@app.post("/predecir", dependencies=[Depends(verificar_clave)])
def predecir(v: Vehiculo):
    datos = {
        "engine_size": v.cilindraje_litros,
        "cylinders": v.cilindros,
        "fuel_cons_comb": v.consumo_l_100km,
        "fuel_cons_comb_mpg": 282.48 / v.consumo_l_100km,
    }
    fuera = [c for c in variables if not rangos[c][0] <= datos[c] <= rangos[c][1]]
    co2 = modelo.predict(pd.DataFrame([datos])[variables])[0]
    return {"co2_g_km": round(float(co2), 1), "variables_fuera_de_rango": fuera}
