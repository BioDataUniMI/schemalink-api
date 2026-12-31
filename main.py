"""SchemaLink API. The endpoints are in routers/, one module for each area."""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

import background
from ontologies.ontologies import router as ontologies_router
from routers import (articles, auth, contributions, conversion, extractions, generation, memory, registries,
                     schemas, statistics, subscriptions, users)


@asynccontextmanager
async def lifespan(app):
    await background.start()
    yield
    background.stop()


app = FastAPI(
    docs_url="/api/docs/", redoc_url="/api/redoc/", openapi_url="/api/openapi.json", lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ontologies_router, prefix="/api")
for module in (auth, users, subscriptions, extractions, contributions, statistics, generation, conversion, registries,
               memory, articles, schemas):
    app.include_router(module.router)
