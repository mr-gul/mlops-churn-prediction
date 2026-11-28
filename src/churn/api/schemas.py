"""Request/response models. Fields = features left after `features.drop` in params.yaml."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

Flag = Annotated[int, Field(ge=0, le=1)]

EXAMPLE = {
    "gender": "Female",
    "age": 37,
    "under_30": 0,
    "senior_citizen": 0,
    "married": 1,
    "partner": 1,
    "dependents": 0,
    "number_of_dependents": 0,
    "referred_a_friend": 1,
    "number_of_referrals": 2,
    "tenure_in_months": 9,
    "offer": None,
    "phone_service": 1,
    "avg_monthly_long_distance_charges": 42.39,
    "multiple_lines": 0,
    "internet_service": 1,
    "internet_type": "Fiber Optic",
    "avg_monthly_gb_download": 16,
    "online_security": 0,
    "online_backup": 1,
    "device_protection_plan": 0,
    "premium_tech_support": 0,
    "streaming_tv": 1,
    "streaming_movies": 0,
    "streaming_music": 0,
    "unlimited_data": 1,
    "contract": "Month-to-Month",
    "paperless_billing": 1,
    "payment_method": "Credit Card",
    "monthly_charge": 79.65,
    "total_charges": 716.85,
    "total_refunds": 0.0,
    "total_extra_data_charges": 0,
    "total_long_distance_charges": 381.51,
    "total_revenue": 1098.36,
}


class Customer(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": EXAMPLE})

    gender: str
    age: int = Field(ge=0, le=120)
    under_30: Flag
    senior_citizen: Flag
    married: Flag
    partner: Flag
    dependents: Flag
    number_of_dependents: int = Field(ge=0)
    referred_a_friend: Flag
    number_of_referrals: int = Field(ge=0)
    tenure_in_months: int = Field(ge=0)
    offer: str | None = None
    phone_service: Flag
    avg_monthly_long_distance_charges: float
    multiple_lines: Flag
    internet_service: Flag
    internet_type: str | None = None
    avg_monthly_gb_download: int = Field(ge=0)
    online_security: Flag
    online_backup: Flag
    device_protection_plan: Flag
    premium_tech_support: Flag
    streaming_tv: Flag
    streaming_movies: Flag
    streaming_music: Flag
    unlimited_data: Flag
    contract: str
    paperless_billing: Flag
    payment_method: str
    monthly_charge: float
    total_charges: float
    total_refunds: float
    total_extra_data_charges: int
    total_long_distance_charges: float
    total_revenue: float


class Prediction(BaseModel):
    churn_probability: float
    churn: bool
    threshold: float
    model_version: str


class BatchRequest(BaseModel):
    customers: list[Customer] = Field(min_length=1, max_length=1000)
