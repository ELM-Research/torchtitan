"""Local HTTP and GE MUSE XML support shared by the Eko and Orah adapters."""

import base64
import json
from math import gcd
import os
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from xml.etree import ElementTree
from zlib import crc32

import numpy as np

# PTB-XL / standard 12-lead order.
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
DEFAULT_PORTS = {"agent": 8001, "orah": 8002}
_LEAD_ALIASES = {lead.upper(): lead for lead in LEADS}
_REQUIRED_LEADS = frozenset({"I", "II", *LEADS[6:]})
_UNIT_TO_MV = {"MICROVOLTS": 1e-3, "MILLIVOLTS": 1.0}


def _resample(signal, rate, target_rate):
    if rate == target_rate:
        return signal
    num_samples = signal.shape[1]
    if target_rate == 250:
        # Match TorchTitan's Orah reasoning adapter (cubic interpolation with endpoints).
        from scipy.interpolate import interp1d

        duration = num_samples / rate
        target_samples = max(1, round(num_samples * target_rate / rate))
        source = np.linspace(0, duration, num_samples, endpoint=True)
        target = np.linspace(0, duration, target_samples, endpoint=True)
        return interp1d(
            source, signal, kind="cubic", axis=1,
            bounds_error=False, fill_value="extrapolate",
        )(target)

    divisor = gcd(target_rate, rate)
    up, down = target_rate // divisor, rate // divisor
    if max(up, down) <= 100:
        from scipy.signal import resample_poly

        return resample_poly(signal, up, down, axis=1)

    from scipy.interpolate import interp1d

    duration = num_samples / rate
    target_samples = max(1, round(num_samples * target_rate / rate))
    source = np.linspace(0, duration, num_samples, endpoint=True)
    target = np.linspace(0, duration, target_samples, endpoint=True)
    return interp1d(
        source, signal, kind="cubic", axis=1,
        bounds_error=False, fill_value="extrapolate",
    )(target)


def read_ecg(xml, target_rate, *, target_length=None):
    if target_rate not in (250, 500):
        raise ValueError("Unsupported target sampling rate.")
    if target_length is not None and target_length < 1:
        raise ValueError("target_length must be positive.")
    try:
        root = ElementTree.fromstring(xml)
    except (ElementTree.ParseError, LookupError) as error:
        raise ValueError("Could not read ECG XML.") from error

    rhythms = root.findall("Waveform[WaveformType='Rhythm']")
    if root.tag != "RestingECG" or len(rhythms) != 1:
        raise ValueError("Expected a GE MUSE RestingECG XML with one rhythm waveform.")
    rhythm = rhythms[0]
    rate = int((rhythm.findtext("SampleBase") or "0").strip())
    if (rate <= 0
            or (rhythm.findtext("SampleExponent") or "0").strip() != "0"
            or (rhythm.findtext("SampleType") or "CONTINUOUS_SAMPLES").strip().upper() != "CONTINUOUS_SAMPLES"):
        raise ValueError("Expected a continuous rhythm ECG recording.")

    leads = {}
    num_samples = None
    for lead in rhythm.findall("LeadData"):
        raw_name = (lead.findtext("LeadID") or "").strip()
        name = _LEAD_ALIASES.get(raw_name.upper())
        if name is None or name in leads:
            raise ValueError("Only standard 12-lead ECGs are supported (unexpected or duplicate lead).")
        units = (lead.findtext("LeadAmplitudeUnits") or "").strip().upper()
        unit_scale = _UNIT_TO_MV.get(units)
        if ((lead.findtext("LeadSampleSize") or "").strip() != "2"
                or unit_scale is None
                or (lead.findtext("LeadOff") or "FALSE").strip().upper() != "FALSE"
                or any((lead.findtext(field) or "0").strip() != "0" for field in
                       ("LeadTimeOffset", "LeadOffsetFirstSample", "FirstSampleBaseline"))):
            raise ValueError(f"Unsupported encoding or disconnected lead {name}.")
        scale = float((lead.findtext("LeadAmplitudeUnitsPerBit") or "0").strip())
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"Invalid calibration for lead {name}.")
        raw = base64.b64decode("".join((lead.findtext("WaveFormData") or "").split()), validate=True)
        if len(raw) < 8 or len(raw) % 2 != 0:
            raise ValueError(f"Invalid waveform length for lead {name}.")
        count = len(raw) // 2
        declared = lead.findtext("LeadSampleCountTotal")
        if declared is not None and declared.strip() and int(declared.strip()) != count:
            raise ValueError(f"Sample count mismatch for lead {name}.")
        if num_samples is None:
            num_samples = count
        elif count != num_samples:
            raise ValueError("All leads must have the same number of samples.")
        checksum = lead.findtext("LeadDataCRC32")
        if checksum is not None and checksum.strip() and crc32(raw) != (int(checksum.strip()) & 0xFFFFFFFF):
            raise ValueError(f"Checksum failed for lead {name}.")
        leads[name] = np.frombuffer(raw, dtype="<i2") * (scale * unit_scale)  # mV

    if not _REQUIRED_LEADS.issubset(leads):
        raise ValueError("A 12-lead ECG requires leads I, II and V1 through V6.")
    declared_leads = rhythm.findtext("NumberofLeads")
    if declared_leads is not None and declared_leads.strip() and len(leads) != int(declared_leads.strip()):
        raise ValueError("The number of leads does not match the recording.")

    i, ii = leads["I"], leads["II"]
    leads.setdefault("III", ii - i)
    leads.setdefault("aVR", -(i + ii) / 2)
    leads.setdefault("aVL", i - ii / 2)
    leads.setdefault("aVF", ii - i / 2)
    signal = np.stack([leads[name] for name in LEADS]).astype(np.float32)

    signal = _resample(signal, rate, target_rate)
    if target_length is not None:
        if signal.shape[1] > target_length:
            signal = signal[:, :target_length]
        elif signal.shape[1] < target_length:
            signal = np.pad(signal, ((0, 0), (0, target_length - signal.shape[1])))

    signal = np.ascontiguousarray(signal, dtype=np.float32)
    if not np.isfinite(signal).all():
        raise ValueError("Invalid signal values.")
    return signal


def parse_request(data):
    messages = data.get("messages") if isinstance(data, dict) else None
    if not isinstance(messages, list) or len(messages) % 2 != 1:
        raise ValueError("Send a conversation ending in a user message.")
    for i, message in enumerate(messages):
        role = "assistant" if i % 2 else "user"
        if (not isinstance(message, dict) or set(message) != {"role", "content"}
                or message["role"] != role or not isinstance(message["content"], str)
                or not message["content"].strip()):
            raise ValueError("Expected alternating user and assistant text.")

    if set(data) - {"messages", "file"}:
        raise ValueError("Only messages and an optional file are accepted.")
    file = data.get("file")
    if file is None:
        return messages, None, None
    if (not isinstance(file, dict) or file.get("type") not in ("xml", "image")
            or not isinstance(file.get("data"), str)):
        raise ValueError("Attach a single ECG XML or image.")
    raw = base64.b64decode(file["data"], validate=True)
    if not raw:
        raise ValueError("Attached file is empty.")
    return messages, file["type"], raw


def serve(name, chat, *, port=None, host="127.0.0.1", info=None, reset=None):
    if port is None:
        port = int(os.getenv(f"{name.upper()}_PORT", DEFAULT_PORTS[name]))
    if not 1 <= port <= 65535:
        raise ValueError(f"Invalid port: {port}")

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, data):
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            if self.path != f"/api/{name}":
                return self.send_error(404)
            self.reply(200, info() if info else {})

        def do_GET(self):
            if self.path != f"/api/{name}":
                return self.send_error(404)
            self.reply(200, info() if info else {})

        def do_POST(self):
            if self.path == f"/api/{name}/reset":
                if reset:
                    reset()
                return self.reply(200, info() if info else {})
            if self.path != f"/api/{name}":
                return self.send_error(404)
            if self.headers.get_content_type() != "application/json":
                return self.reply(415, {"error": "Expected JSON."})
            try:
                size = int(self.headers.get("Content-Length", 0))
                if size <= 0:
                    return self.reply(400, {"error": "Empty request."})
<<<<<<< HEAD
                result = chat(*parse_request(json.loads(self.rfile.read(size))))
=======
                messages, kind, raw = parse_request(json.loads(self.rfile.read(size)))
            except ValueError as error:
                return self.reply(400, {"error": str(error)})

            if "text/event-stream" in (self.headers.get("Accept") or "").lower():
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                lock = threading.Lock()
                closed = False

                def emit(event):
                    nonlocal closed
                    if closed:
                        return
                    chunk = f"data: {json.dumps(event)}\n\n".encode()
                    with lock:
                        try:
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        except OSError:
                            closed = True

                try:
                    result = chat(messages, kind, raw, emit=emit)
                except InterruptedError:
                    emit({"type": "error", "error": "Interrupted."})
                except ValueError as error:
                    emit({"type": "error", "error": str(error)})
                except Exception:
                    traceback.print_exc()
                    emit({"type": "error", "error": f"Generation failed. Check the {name} server."})
                else:
                    emit({"type": "done", **(result if isinstance(result, dict) else {"answer": result})})
                return

            try:
                result = chat(messages, kind, raw)
>>>>>>> 349e9a73782217df47353016afdf1dd3ad0eb5bd
            except ValueError as error:
                return self.reply(400, {"error": str(error)})
            except Exception:
                traceback.print_exc()
                return self.reply(502, {"error": f"Generation failed. Check the {name} server."})
            self.reply(200, result if isinstance(result, dict) else {"answer": result})

    with ThreadingHTTPServer((host, port), Handler) as server:
        print(f"{name} listening on http://{host}:{port}", flush=True)
        server.serve_forever()
