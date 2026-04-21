from fastapi import FastAPI
from app import lambda_handler

app = FastAPI()

@app.post("/search")
async def search(payload: dict):
    response = lambda_handler(payload, {})
    return {
        "statusCode": response["statusCode"],
        "body": response["body"]
    }
