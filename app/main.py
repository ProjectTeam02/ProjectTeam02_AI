# 파일 역할: FastAPI 애플리케이션을 생성하고 프로젝트 라우터를 등록합니다.
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import tutor_resources
from app.api.v1.routers.health import router as health_router
from app.api.v1.routers.question_generation import (
    router as question_generation_router,
)
from app.api.v1.routers.tutor import internal_router
from app.api.v1.routers.tutor import router as tutor_router
from app.core.config import get_settings
from app.core.logging import configure_logging

configure_logging()



@asynccontextmanager
async def lifespan(_: FastAPI):
    # 튜터 공유 자원을 만들고 예열한다(외부 API 호출·테이블 생성 없음).
    await tutor_resources.startup(get_settings())
    yield
    await tutor_resources.shutdown()


app = FastAPI(title="Leren에 오신걸 환영합니다", version="0.1.0", lifespan=lifespan)

app.include_router(health_router)
app.include_router(tutor_router, prefix="/api")
app.include_router(internal_router, prefix="/internal/v1")
app.include_router(question_generation_router, prefix="/internal/v1")


@app.get("/")
def root() -> dict[str, str]:
    return {"status": "success", "message": "Leren AI Server is running!"}
