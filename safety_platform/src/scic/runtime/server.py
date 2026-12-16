"""FastAPI + WebSocket server exposing /api/info, /api/command, /ws/telemetry, and static assets."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from scic.runtime.runner import ControlRunner
from scic.types import PLATFORM_ROOT


def create_app(
    runner: ControlRunner,
    *,
    auto_start: bool = True,
    dashboard_dist_dir: Path | None = None,
    telemetry_hz: float = 30.0,
) -> FastAPI:
    """Create FastAPI app wired to a ControlRunner instance."""
    dist_dir = dashboard_dist_dir or (PLATFORM_ROOT / "dashboard" / "dist")
    assets_dir = PLATFORM_ROOT / "assets" / "robots"
    ws_period = 1.0 / max(1.0, float(telemetry_hz))

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if auto_start:
            runner.start()
        try:
            yield
        finally:
            if auto_start:
                runner.stop()

    app = FastAPI(title="Safety-Critical Adaptive Impedance Platform", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if assets_dir.exists():
        app.mount("/assets/robots", StaticFiles(directory=str(assets_dir)), name="robot_assets")

    @app.get("/api/info")
    async def get_info() -> dict[str, Any]:
        return runner.get_info()

    @app.get("/api/health")
    async def get_health() -> dict[str, Any]:
        frame = runner.get_latest_frame()
        return {
            "ok": True,
            "state": runner.fsm_state.value,
            "robot": runner.spec.name,
            "mode": runner.backend.mode,
            "t_s": frame.t_s if frame is not None else 0.0,
        }

    @app.post("/api/command")
    async def post_command(body: dict[str, Any]) -> dict[str, Any]:
        try:
            result = runner.handle_command(body)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not result.get("ok", False):
            raise HTTPException(status_code=400, detail=result.get("error", "Command failed"))
        return result

    @app.websocket("/ws/telemetry")
    async def ws_telemetry(websocket: WebSocket) -> None:
        await websocket.accept()
        stop_sender = asyncio.Event()

        async def sender() -> None:
            while not stop_sender.is_set():
                frame = runner.get_latest_frame()
                if frame is not None:
                    await websocket.send_json(frame.to_dict())
                await asyncio.sleep(ws_period)

        send_task = asyncio.create_task(sender())
        try:
            while True:
                data = await websocket.receive_json()
                if isinstance(data, dict):
                    try:
                        runner.handle_command(data)
                    except Exception as exc:
                        await websocket.send_json({"type": "error", "error": str(exc)})
        except WebSocketDisconnect:
            pass
        finally:
            stop_sender.set()
            send_task.cancel()
            try:
                await send_task
            except asyncio.CancelledError:
                pass

    if dist_dir.exists() and (dist_dir / "index.html").exists():
        app.mount("/assets", StaticFiles(directory=str(dist_dir / "assets")), name="dashboard_assets")

        dist_root = dist_dir.resolve()

        @app.get("/{full_path:path}")
        async def serve_spa(full_path: str):
            if full_path:
                candidate = (dist_root / full_path).resolve()
                if candidate.is_relative_to(dist_root) and candidate.is_file():
                    return FileResponse(str(candidate))
            return FileResponse(str(dist_root / "index.html"))
    else:
        @app.get("/")
        async def root_status() -> JSONResponse:
            return JSONResponse(
                {
                    "status": "backend_ready",
                    "dashboard_built": False,
                    "api_info": "/api/info",
                    "ws_telemetry": "/ws/telemetry",
                }
            )

    return app
