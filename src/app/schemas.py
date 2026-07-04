from typing import Literal

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    Pclass: Literal[1, 2, 3]
    Sex: Literal["male", "female"]
    Age: float = Field(ge=0, le=100)
    SibSp: int = Field(ge=0, le=10)
    Parch: int = Field(ge=0, le=10)
    Fare: float = Field(ge=0)
    Embarked: Literal["C", "Q", "S"]


class PredictResponse(BaseModel):
    survived: bool
    probability: float
    model_version: str
