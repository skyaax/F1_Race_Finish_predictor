from typing import Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from joblib import load
import util

app = FastAPI(
    title="F1 ML API",
    description="REST API for Formula 1 race finish position prediction using historical form and circuit metrics."
)

model = load("model_f1.joblib")

class FormulaInput(BaseModel):
    grid_position: int = Field(..., ge=1, le=24, description="Starting grid position (1 to 24)")
    driver_name: str = Field(..., description="Full driver name, e.g. 'Max Verstappen'")
    track_name: str = Field(..., description="Grand Prix name, e.g. 'Bahrain Grand Prix'")
    season: int = Field(..., ge=2021, description="Championship season, e.g. 2024")
    constructor_name: Optional[str] = Field(None, description="Constructor/Team name, e.g. 'Red Bull Racing'")
    q2_seconds: Optional[float] = Field(None, description="Q2 qualifying lap time in seconds (optional)")
    q3_seconds: Optional[float] = Field(None, description="Q3 qualifying lap time in seconds (optional)")
    driver_form_last5: Optional[float] = Field(None, description="Driver average finish over last 5 races (optional)")
    constructor_form_last5: Optional[float] = Field(None, description="Constructor average finish over last 5 races (optional)")
    circuit_avg_finish: Optional[float] = Field(None, description="Driver average finish at this circuit (optional)")
    circuit_avg_points: Optional[float] = Field(None, description="Driver average points at this circuit (optional)")
    circuit_avg_gained_positions: Optional[float] = Field(None, description="Driver average gained positions at this circuit (optional)")

@app.get("/")
def health_check():
    return {"status": "API is running"}

@app.post("/predict")
def predict(data: FormulaInput):
    try:
        features = util.build_features(
            driver_name=data.driver_name,
            track_name=data.track_name,
            season=data.season,
            grid_position=data.grid_position,
            constructor_name=data.constructor_name,
            q2_seconds=data.q2_seconds,
            q3_seconds=data.q3_seconds,
            driver_form_last5=data.driver_form_last5,
            constructor_form_last5=data.constructor_form_last5,
            circuit_avg_finish=data.circuit_avg_finish,
            circuit_avg_points=data.circuit_avg_points,
            circuit_avg_gained_positions=data.circuit_avg_gained_positions
        )
        prediction = float(model.predict(features)[0])
        return {
            "prediction": round(prediction, 2),
            "predicted_finish_position": max(1, int(round(prediction)))
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))