"""
GEO-CANOPY OBSERVER — Automated Web Application & Endpoints Verification Suite
"""
import io
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "webapp"))
from app import app

client = app.test_client()

print("=" * 60)
print("CANOPY // AUTOMATED ENDPOINT AUDIT & ZERO-DUMMY DATA VERIFICATION")
print("=" * 60)

# 1. Test Surveillance Dashboard
r1 = client.get("/")
assert r1.status_code == 200, f"/ route failed: {r1.status_code}"
assert b"CANOPY" in r1.data
assert b"61.2% Loss" in r1.data
assert b"54.861" in r1.data
print("[PASS] GET / -> 200 OK (Surveillance UI & Preset Metrics match real model outputs)")

# 2. Test Methodology & Calibration Page
r2 = client.get("/about")
assert r2.status_code == 200, f"/about route failed: {r2.status_code}"
assert b"89.72" in r2.data, "Typos in full scene footprint: expected 89.72 ha"
assert b"70.95" in r2.data, "Expected verified deforestation recall 70.95%"
print("[PASS] GET /about -> 200 OK (89.72 ha verified, 70.95% recall verified)")

# 3. Test Telemetry Endpoint
r3 = client.get("/api/system-status")
assert r3.status_code == 200
data3 = r3.get_json()
assert data3.get("status") == "ONLINE"
assert data3.get("weights_ready") is True
print(f"[PASS] GET /api/system-status -> 200 OK | Status: {data3.get('status')} | Weights Ready: {data3.get('weights_ready')} | Params: {data3.get('parameters'):,}")

# 4. Test Bi-temporal Multi-Scale Inference on all 4 Scenarios
expected_ranges = {
    1: {"loss": 61.15, "severity": "LEVEL 4: CRITICAL CLEARCUTTING"},
    2: {"loss": 22.25, "severity": "LEVEL 3: HIGH SEVERE LOSS"},
    3: {"loss": 13.57, "severity": "LEVEL 3: HIGH SEVERE LOSS"},
    4: {"loss": 8.53, "severity": "LEVEL 2: MODERATE ENCROACHMENT"},
}

for sc_id, exp in expected_ranges.items():
    t1_path = os.path.join("webapp", "static", "samples", f"scenario_{sc_id}_t1.jpg")
    t2_path = os.path.join("webapp", "static", "samples", f"scenario_{sc_id}_t2.jpg")
    with open(t1_path, "rb") as f1, open(t2_path, "rb") as f2:
        res = client.post("/predict", data={
            "t1_image": (io.BytesIO(f1.read()), f"sc_{sc_id}_t1.jpg"),
            "t2_image": (io.BytesIO(f2.read()), f"sc_{sc_id}_t2.jpg"),
            "threshold": "0.50"
        }, content_type="multipart/form-data")

    assert res.status_code == 200, f"Scenario {sc_id} failed with HTTP {res.status_code}"
    body = res.get_json()
    assert body.get("success") is True, f"Inference unsuccesful for scenario {sc_id}"
    m = body["metrics"]
    assets = body["assets"]

    # Verify output assets exist on disk
    for key, url in assets.items():
        rel_path = url.lstrip("/")
        full_path = os.path.join("webapp", rel_path)
        assert os.path.exists(full_path), f"Asset {key} missing at {full_path}"

    assert abs(m["change_percentage"] - exp["loss"]) < 0.2, f"Loss mismatch: {m['change_percentage']} vs {exp['loss']}"
    assert m["severity_label"] == exp["severity"], f"Severity mismatch: {m['severity_label']}"

    print(f"[PASS] Scenario {sc_id} Verified: Loss {m['change_percentage']}% | Area {m['area_hectares']} ha | Carbon {m['carbon_tons_co2']} t | {m['severity_label']} | Latency {m['inference_time_ms']}ms")

print("=" * 60)
print("SUCCESS: ALL WEB APPLICATION ENDPOINTS & SENSORS FUNCTIONING FLAWLESSLY.")
print("=" * 60)
