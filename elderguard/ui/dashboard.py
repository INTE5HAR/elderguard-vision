"""The local dashboard. Listens on this computer only."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ..incident import Action, Incident, Observation, Posture
from ..monitor import Monitor
from ..pipeline import View
from ..zones import ZoneKind, Zones, parse, to_json

PAGE = Path(__file__).with_name("dashboard.html")


@dataclass(frozen=True, slots=True)
class Mode:
    demo: bool = False
    alerts_real: bool = False  # False: messages are printed, not sent to a phone


class Press(BaseModel):
    action: Action


class ZoneIn(BaseModel):
    kind: ZoneKind
    points: list[tuple[float, float]]


def create_app(monitor: Monitor, view: View, zones: Zones, mode: Mode) -> FastAPI:
    app = FastAPI(title="ElderGuard Vision", docs_url=None, redoc_url=None, openapi_url=None)
    # Together these stop a web page open in the same browser from reading the camera view
    # or closing an incident: it can neither use another host name nor send this header.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.method not in ("GET", "HEAD") and "x-elderguard" not in request.headers:
            return JSONResponse({"detail": "Missing X-ElderGuard header"}, status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(PAGE)

    @app.get("/api/state")
    def state() -> dict:
        now = monitor.clock.now()
        inc = monitor.incident
        reading = view.reading
        return {
            "now": now,
            "mode": asdict(mode),
            "feed_ok": monitor.feed_ok,
            "fps": round(view.fps, 1),
            "posture": _posture(reading.obs) if reading else None,
            "show_video": view.show_video,
            "incident": _incident(inc, monitor, now) if inc else None,
            "events": [asdict(e) for e in monitor.store.events(40)],
            "messages": [
                {
                    "t": m.created_at,
                    "contact": m.contact,
                    "text": m.text,
                    "status": m.status,
                    "error": m.last_error,
                }
                for m in monitor.store.messages(12)
            ],
        }

    @app.get("/api/view.jpg")
    def picture() -> Response:
        return _jpeg(view.jpeg())

    @app.get("/api/snapshot.jpg")
    def snapshot() -> Response:
        """One real picture of the room, only when asked for, to draw zones on."""
        return _jpeg(view.jpeg(raw=True))

    @app.get("/api/zones")
    def get_zones() -> list[dict]:
        return to_json(zones.all)

    @app.put("/api/zones")
    def put_zones(body: list[ZoneIn]) -> list[dict]:
        try:
            zones.replace(parse([z.model_dump() for z in body]))
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        return to_json(zones.all)

    @app.post("/api/incidents/{incident_id}/respond")
    def respond(incident_id: str, press: Press) -> dict:
        # The dashboard has no logins, so all it knows is that someone is at the computer.
        who = "The person at home" if press.action is Action.IM_OKAY else "Someone at home"
        if not monitor.respond(incident_id, press.action, who):
            raise HTTPException(409, "This incident is already closed")
        return {"ok": True}

    return app


def _posture(obs: Observation) -> str:
    return "resting" if obs.posture is Posture.LOW and not obs.on_floor else obs.posture.value


def _jpeg(data: bytes | None) -> Response:
    if data is None:
        raise HTTPException(503, "No picture yet")
    return Response(data, media_type="image/jpeg")


def _incident(inc: Incident, monitor: Monitor, now: float) -> dict:
    next_tier, next_in = monitor.next_alert(inc, now)
    return {
        "id": inc.id,
        "cause": inc.cause,
        "opened_at": inc.opened_at,
        "status": inc.status,
        "next_tier": next_tier,
        "next_in": next_in,
        "paused_until": inc.paused_until,
        "acked_by": inc.acked_by,
        "upright": inc.upright_notified,
    }
