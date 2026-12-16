from pydantic import BaseModel, Field
from typing import Literal


class RiskRequest(BaseModel):
    driving_experience_years: int = Field(ge=0, le=50)
    vehicle_age: int = Field(ge=0, le=25)
    annual_mileage: int = Field(ge=1000, le=40000)
    previous_claims: int = Field(ge=0, le=10)
    vehicle_power_kw: int = Field(ge=40, le=250)


class RiskResponse(BaseModel):
    claim_probability: float = Field(ge=0, le=1)
    risk_level: Literal['low', 'medium', 'high']
    model_version: str
