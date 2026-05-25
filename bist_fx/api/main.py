"""FastAPI backend for BIST-FX Direction Prediction."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from bist_fx.api.server import server
from bist_fx.api.routes import assets, metrics, history, forecast, summary, multihorizon


@asynccontextmanager
async def lifespan(app: FastAPI):
    server.load_data()
    yield


app = FastAPI(
    title="BIST-FX Prediction API",
    description="Multi-asset financial forecasting with LSTM",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(assets.router,   prefix="/api")
app.include_router(metrics.router,  prefix="/api")
app.include_router(history.router,  prefix="/api")
app.include_router(forecast.router,      prefix="/api")
app.include_router(summary.router,       prefix="/api")
app.include_router(multihorizon.router,  prefix="/api")


@app.get("/")
async def root():
    return {"message": "BIST-FX Prediction API", "version": "1.0.0"}
