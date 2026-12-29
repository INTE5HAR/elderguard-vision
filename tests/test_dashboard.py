import numpy as np
import pytest
from fastapi.testclient import TestClient

from elderguard.clock import FakeClock
from elderguard.config import Contact
from elderguard.detector import FallDetector
from elderguard.incident import Observation, Posture
from elderguard.monitor import Monitor
from elderguard.pipeline import View
from elderguard.store import Store
from elderguard.ui.dashboard import Mode, create_app
from elderguard.zones import Zones

HEADERS = {"X-ElderGuard": "1"}
CONTACT = Contact("Rina", 987654321, primary=True)


@pytest.fixture
def site():
    clock, view, zones = FakeClock(), View(), Zones()
    monitor = Monitor(Store(":memory:"), contacts=[CONTACT], clock=clock)
    view.update(
        np.zeros((90, 160, 3), np.uint8), None, FallDetector().update(0, None, None, 160, 90)
    )
    app = create_app(monitor, view, zones, Mode())
    client = TestClient(app, base_url="http://localhost")
    client.monitor, client.clock = monitor, clock
    return client


def fall(site):
    m, clock = site.monitor, site.clock
    m.observe(Observation(clock.now(), Posture.LOW, True, fall=True))
    for _ in range(35):
        m.observe(Observation(clock.advance(0.1), Posture.LOW, True))
    return m.incident.id


def test_state_and_im_okay(site):
    assert site.get("/api/state").json()["incident"] is None
    incident_id = fall(site)
    inc = site.get("/api/state").json()["incident"]
    assert inc["id"] == incident_id and inc["next_tier"] == 1 and 25 < inc["next_in"] <= 30
    url = f"/api/incidents/{incident_id}/respond"
    assert site.post(url, json={"action": "im_okay"}, headers=HEADERS).status_code == 200
    assert site.monitor.incident is None
    assert site.post(url, json={"action": "im_okay"}, headers=HEADERS).status_code == 409


def test_other_web_pages_cannot_close_an_incident(site):
    url = f"/api/incidents/{fall(site)}/respond"
    assert site.post(url, json={"action": "im_okay"}).status_code == 403
    evil = {**HEADERS, "Host": "evil.example"}
    assert site.post(url, json={"action": "im_okay"}, headers=evil).status_code == 400
    assert site.monitor.incident


def test_chat_ids_never_reach_the_browser(site):
    fall(site)
    site.clock.advance(30)
    site.monitor.tick()  # alerts the contact
    state = site.get("/api/state").text
    assert CONTACT.name in state and str(CONTACT.chat_id) not in state


def test_zones_round_trip_and_reject_nonsense(site):
    bed = [{"kind": "bed", "points": [[0, 0], [0.5, 0], [0.5, 0.5]]}]
    assert site.put("/api/zones", json=bed, headers=HEADERS).json() == bed
    bad = [{"kind": "bed", "points": [[0, 0]]}]
    assert site.put("/api/zones", json=bad, headers=HEADERS).status_code == 422
    assert site.get("/api/zones").json() == bed


def test_pictures_and_page(site):
    assert site.get("/api/view.jpg").headers["content-type"] == "image/jpeg"
    assert "ElderGuard" in site.get("/").text
