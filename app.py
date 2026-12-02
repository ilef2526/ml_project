
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import predict_customer


# Create FastAPI application
app = FastAPI(
    title="Customer Churn Prediction API",
    description="API for predicting customer churn",
    version="1.0.0",
)


# Define the input data structure
class Customer(BaseModel):
    CreditScore: int = Field(ge=0, le=1000)
    Gender: str
    Age: int = Field(gt=0)
    Tenure: int = Field(ge=0)
    Balance: float = Field(ge=0)
    NumOfProducts: int = Field(gt=0)
    HasCrCard: int = Field(ge=0, le=1)
    IsActiveMember: int = Field(ge=0, le=1)
    EstimatedSalary: float = Field(ge=0)


# Root endpoint
@app.get("/")
def home():
    return {
        "message": "Customer Churn Prediction API is running"
    }


# Prediction endpoint
@app.post("/predict")
def predict(customer: Customer):
    try:
        customer_data = customer.model_dump()

        result = predict_customer(customer_data)

        return result

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Prediction error: " + str(error),
        )

