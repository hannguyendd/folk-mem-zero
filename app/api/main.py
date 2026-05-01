from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routers.memories import router as memories_router
from app.config import get_settings
from app.dependencies import create_memory


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.memory = create_memory(settings)
    yield
    app.state.memory.close()


app = FastAPI(lifespan=lifespan)
app.include_router(memories_router)
