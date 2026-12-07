from transformers import VitsModel, AutoTokenizer
import torch
import scipy.io.wavfile
from flask import Flask, request, jsonify, render_template, send_file, session, redirect, url_for
from pathlib import Path
from datetime import datetime
from piper import PiperVoice
import wave
import uuid
import os
import re
import numpy as np
import joblib
import sqlite3
from database import (
    init_db,
    create_user,
    authenticate_user,
    get_user,
    set_user_language,
    add_scan,
    get_scan_history,
    create_feed_product,
    get_feed_product,
)
from predict_protein import predict_feed_quality
from predict_mold import predict_silage
from quality_standards import assess_feed_quality
app = Flask(__name__, template_folder="templates")
app.secret_key = os.environ.get("GAUSAMRIDDHI_SECRET", "gau-samriddhi-v1-dev-secret-change-me")
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

WAVELENGTHS = [410, 435, 460, 485, 510, 535, 560, 585, 610, 645, 680, 705, 730, 760, 810, 860, 900, 940]


def current_user_id():
    return session.get("user_id")


def login_required_json():
    if not current_user_id():
        return jsonify({"success": False, "error": "Please login first."}), 401
    return None


def generate_sensor_readings():
    input_scaler = joblib.load("as7265x_gru_scaler.pkl")
    random_scaled_values = np.random.normal(loc=0.0, scale=0.65, size=18).reshape(1, 18)
    sensor_values = input_scaler.inverse_transform(random_scaled_values)[0]
    lower_bound = input_scaler.mean_ - 2.5 * input_scaler.scale_
    upper_bound = input_scaler.mean_ + 2.5 * input_scaler.scale_
    sensor_values = np.clip(sensor_values, lower_bound, upper_bound)
    return np.round(sensor_values, 2).tolist()


def generate_silage_batch_id():
    """Generate the next unique SILAGE-YYYY-NNN scan Batch ID."""
    year = datetime.now().year
    prefix = f"SILAGE-{year}-"
    conn = __import__("database").get_connection()
    try:
        rows = conn.execute(
            "SELECT batch_id FROM scan_history WHERE scan_type = 'silage' AND batch_id LIKE ?",
            (prefix + "%",),
        ).fetchall()
    finally:
        conn.close()

    highest = 0
    for row in rows:
        value = row["batch_id"] if row["batch_id"] else ""
        match = re.match(r"^SILAGE-\d{4}-(\d+)$", value)
        if match:
            highest = max(highest, int(match.group(1)))

    return f"{prefix}{highest + 1:03d}"


@app.route("/")
def home():
    if not current_user_id():
        return redirect(url_for("login_page"))
    return render_template("index.html")


@app.route("/login", methods=["GET", "POST"])
def login_page():
    if request.method == "GET":
        if current_user_id():
            return redirect(url_for("home"))
        return render_template("login.html")

    data = request.get_json(silent=True) or request.form
    phone = str(data.get("phone", "")).strip()
    password = str(data.get("password", ""))
    if not phone or not password:
        return jsonify({"success": False, "error": "Phone number and password are required."}), 400

    user = authenticate_user(phone, password)
    if not user:
        return jsonify({"success": False, "error": "Invalid phone number or password."}), 401

    session.clear()
    session["user_id"] = user["id"]
    return jsonify({"success": True, "user": {"id": user["id"], "name": user["name"], "language": user.get("language", "hi")}})


@app.route("/signup", methods=["GET", "POST"])
def signup_page():
    if request.method == "GET":
        if current_user_id():
            return redirect(url_for("home"))
        return render_template("signup.html")

    data = request.get_json(silent=True) or request.form
    name = str(data.get("name", "")).strip()
    phone = str(data.get("phone", "")).strip()
    password = str(data.get("password", ""))

    if len(name) < 2:
        return jsonify({"success": False, "error": "Please enter your name."}), 400
    if len(phone) < 6:
        return jsonify({"success": False, "error": "Please enter a valid phone number."}), 400
    if len(password) < 6:
        return jsonify({"success": False, "error": "Password must be at least 6 characters."}), 400

    try:
        user_id = create_user(name, phone, password, "hi")
    except sqlite3.IntegrityError:
        return jsonify({"success": False, "error": "An account with this phone number already exists."}), 409

    session.clear()
    session["user_id"] = user_id
    return jsonify({"success": True})


@app.route("/logout", methods=["POST", "GET"])
def logout():
    session.clear()
    if request.method == "GET":
        return redirect(url_for("login_page"))
    return jsonify({"success": True})


@app.route("/api/me")
def api_me():
    if not current_user_id():
        return jsonify({"success": False, "error": "Not logged in."}), 401
    user = get_user(current_user_id())
    if not user:
        session.clear()
        return jsonify({"success": False, "error": "User account not found."}), 401
    return jsonify({"success": True, "user": user})



@app.route("/api/language", methods=["POST"])
def api_language():
    if not current_user_id():
        return jsonify({"success": False, "error": "Please login first."}), 401

    data = request.get_json(silent=True) or {}
    language = str(data.get("language", "hi")).strip().lower()

    allowed_languages = {"hi", "en", "kn", "te", "ta", "mr"}
    if language not in allowed_languages:
        return jsonify({"success": False, "error": "Unsupported language."}), 400

    set_user_language(current_user_id(), language)
    return jsonify({"success": True, "language": language})


@app.route("/api/history")
def api_history():
    if not current_user_id():
        return jsonify({"success": False, "error": "Please login first."}), 401
    return jsonify({"success": True, "history": get_scan_history(current_user_id())})

@app.route("/api/history/stats")
def api_history_stats():
    auth_error = login_required_json()
    if auth_error:
        return auth_error

    conn = __import__("database").get_connection()
    try:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_scans,
                SUM(CASE WHEN scan_type = 'feed' THEN 1 ELSE 0 END) AS feed_scans,
                SUM(CASE WHEN scan_type = 'silage' THEN 1 ELSE 0 END) AS silage_scans
            FROM scan_history
            WHERE user_id = ?
            """,
            (current_user_id(),),
        ).fetchone()

        return jsonify({
            "success": True,
            "stats": {
                "total_scans": int(row["total_scans"] or 0),
                "feed_scans": int(row["feed_scans"] or 0),
                "silage_scans": int(row["silage_scans"] or 0),
            },
        })
    finally:
        conn.close()

# ============================================================
# FEED PRODUCT / BATCH API
# ============================================================

@app.route("/api/feed-products", methods=["POST"])
def api_create_feed_product():
    auth_error = login_required_json()
    if auth_error:
        return auth_error

    data = request.get_json(silent=True) or {}

    batch_id = str(data.get("batch_id", "")).strip()
    manufacturer = str(data.get("manufacturer", "")).strip()
    origin = str(data.get("origin", "")).strip()
    manufacturing_date = str(
        data.get("manufacturing_date", "")
    ).strip()
    expiry_date = str(
        data.get("expiry_date", "")
    ).strip()

    if not batch_id:
        return jsonify({
            "success": False,
            "error": "Batch ID is required."
        }), 400

    if not manufacturer:
        return jsonify({
            "success": False,
            "error": "Manufacturer is required."
        }), 400

    if not origin:
        return jsonify({
            "success": False,
            "error": "Origin is required."
        }), 400

    if not manufacturing_date:
        return jsonify({
            "success": False,
            "error": "Manufacturing date is required."
        }), 400

    if not expiry_date:
        return jsonify({
            "success": False,
            "error": "Expiry date is required."
        }), 400

    try:
        product_id = create_feed_product(
            batch_id=batch_id,
            manufacturer=manufacturer,
            origin=origin,
            manufacturing_date=manufacturing_date,
            expiry_date=expiry_date,
        )

        product = get_feed_product(batch_id)

        return jsonify({
            "success": True,
            "product_id": product_id,
            "product": product,
        })

    except sqlite3.IntegrityError:
        return jsonify({
            "success": False,
            "error": "A feed product with this Batch ID already exists."
        }), 409

    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route("/api/feed-products/<batch_id>", methods=["GET"])
def api_get_feed_product(batch_id):
    auth_error = login_required_json()
    if auth_error:
        return auth_error

    batch_id = batch_id.strip()

    if not batch_id:
        return jsonify({
            "success": False,
            "error": "Batch ID is required."
        }), 400

    try:
        product = get_feed_product(batch_id)

        if not product:
            return jsonify({
                "success": False,
                "error": "Feed batch not found."
            }), 404

        return jsonify({
            "success": True,
            "product": product,
        })

    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route("/api/feed-products/demo", methods=["POST"])
def api_create_demo_feed_product():
    auth_error = login_required_json()
    if auth_error:
        return auth_error

    try:
        product_id = create_feed_product(
            batch_id="FEED-2026-001",
            manufacturer="Demo Feed Industries",
            origin="Karnataka",
            manufacturing_date="2026-09-01",
            expiry_date="2027-03-01",
        )

        product = get_feed_product("FEED-2026-001")

        return jsonify({
            "success": True,
            "product_id": product_id,
            "product": product,
        })

    except sqlite3.IntegrityError:
        product = get_feed_product("FEED-2026-001")

        return jsonify({
            "success": True,
            "message": "Demo batch already exists.",
            "product": product,
        })

    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500
    
@app.route("/scan/feed", methods=["POST"])
def scan_feed():
    auth_error = login_required_json()
    if auth_error:
        return auth_error
    try:
        sensor_readings = generate_sensor_readings()
        prediction = predict_feed_quality(sensor_readings)
        return jsonify({"success": True, "scan_type": "feed", "wavelengths": WAVELENGTHS, "sensor_readings": sensor_readings, "prediction": prediction})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/predict/protein", methods=["POST"])
def predict_protein():
    auth_error = login_required_json()
    if auth_error:
        return auth_error

    data = request.get_json(silent=True) or {}
    batch_id = data.get("batch_id")
    if batch_id:
        batch_id = str(batch_id).strip()

    try:
        # The trained GRU expects exactly the 18 AS7265X-style channels
        # defined in WAVELENGTHS. Generate them on the backend so the
        # browser cannot accidentally send a mismatched wavelength set.
        sensor_readings = data.get("sensor_readings")
        if sensor_readings is None:
            sensor_readings = generate_sensor_readings()

        result = predict_feed_quality(sensor_readings)

        scan_type = data.get("scan_type", "feed")

        if scan_type not in {"feed", "silage"}:
            scan_type = "feed"

        # Silage scans receive an automatic traceability Batch ID.
        if scan_type == "silage" and not batch_id:
            batch_id = generate_silage_batch_id()

        # Prototype quality indicators. In the real hardware version these
        # will come from the pH/toxin sensing path instead of simulation.
        ph = data.get("pH")
        if ph is None:
            ph = round(float(np.random.uniform(3.85, 4.40)), 2)

        aflatoxin = data.get("Aflatoxin")
        if aflatoxin is None:
            aflatoxin = int(np.random.randint(5, 21))

        # Feed type is intentionally optional.
        # We will add a proper feed-type selection later.
        feed_type = data.get("feed_type")

        recommendation = assess_feed_quality(
            protein=result.get("Protein"),
            fdn=result.get("FDN"),
            fda=result.get("FDA"),
            aflatoxin_b1=aflatoxin,
            feed_type=feed_type
        )

        add_scan(
    current_user_id(),
    scan_type,
    batch_id=batch_id,
    protein=result.get("Protein"),
    fdn=result.get("FDN"),
    fda=result.get("FDA"),
    ph=ph,
    aflatoxin=aflatoxin
)

        return jsonify({
            "success": True,
            "scan_type": scan_type,
            "batch_id": batch_id,
            "wavelengths": WAVELENGTHS,
            "sensor_readings": sensor_readings,
            "prediction": result,
            "recommendation": recommendation,
            "pH": ph,
            "Aflatoxin": aflatoxin
        })

    except ValueError as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 400

    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route("/predict/mold", methods=["POST"])
def predict_mold():
    auth_error = login_required_json()
    if auth_error:
        return auth_error
    if "image" not in request.files:
        return jsonify({"success": False, "error": "Please upload an image."}), 400
    image = request.files["image"]
    if image.filename == "":
        return jsonify({"success": False, "error": "No image selected."}), 400
    try:
        image_path = Path("uploaded_silage_image.jpg")
        image.save(image_path)
        result = predict_silage(image_path)
        return jsonify({"success": True, "prediction": result})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/history/silage", methods=["POST"])
def save_silage_history():
    auth_error = login_required_json()
    if auth_error:
        return auth_error
    data = request.get_json(silent=True) or {}
    try:
        conn = __import__("database").get_connection()
        batch_id = str(data.get("batch_id", "")).strip()

        if batch_id:
            row = conn.execute(
                "SELECT id FROM scan_history WHERE user_id = ? AND scan_type = 'silage' AND batch_id = ? ORDER BY id DESC LIMIT 1",
                (current_user_id(), batch_id)
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT id FROM scan_history WHERE user_id = ? AND scan_type = 'silage' ORDER BY id DESC LIMIT 1",
                (current_user_id(),)
            ).fetchone()
        if row:
            conn.execute("""
                UPDATE scan_history
                SET ph = ?, aflatoxin = ?, mold_prediction = ?, mold_confidence = ?
                WHERE id = ? AND user_id = ?
            """, (data.get("pH"), data.get("Aflatoxin"), data.get("Mold"), data.get("MoldConfidence"), row["id"], current_user_id()))
            conn.commit()
        conn.close()
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


VOICE_PATH = r"voices\hi_IN-pratham-medium.onnx"
voice = PiperVoice.load(VOICE_PATH)

print("Loading Kannada TTS model...")

KANNADA_MODEL = VitsModel.from_pretrained("facebook/mms-tts-kan")
KANNADA_TOKENIZER = AutoTokenizer.from_pretrained("facebook/mms-tts-kan")

print("Kannada TTS model loaded successfully.")

def number_to_kannada_words(value):
    """
    Convert a decimal number such as 12.5 into Kannada words.
    Designed for feed-quality values.
    """

    ones = {
        0: "ಸೊನ್ನೆ",
        1: "ಒಂದು",
        2: "ಎರಡು",
        3: "ಮೂರು",
        4: "ನಾಲ್ಕು",
        5: "ಐದು",
        6: "ಆರು",
        7: "ಏಳು",
        8: "ಎಂಟು",
        9: "ಒಂಬತ್ತು",
        10: "ಹತ್ತು",
        11: "ಹನ್ನೊಂದು",
        12: "ಹನ್ನೆರಡು",
        13: "ಹದಿಮೂರು",
        14: "ಹದಿನಾಲ್ಕು",
        15: "ಹದಿನೈದು",
        16: "ಹದಿನಾರು",
        17: "ಹದಿನೇಳು",
        18: "ಹದಿನೆಂಟು",
        19: "ಹತ್ತೊಂಬತ್ತು",
        20: "ಇಪ್ಪತ್ತು",
        21: "ಇಪ್ಪತ್ತೊಂದು",
        22: "ಇಪ್ಪತ್ತೆರಡು",
        23: "ಇಪ್ಪತ್ತಮೂರು",
        24: "ಇಪ್ಪತ್ತನಾಲ್ಕು",
        25: "ಇಪ್ಪತ್ತೈದು",
        26: "ಇಪ್ಪತ್ತಾರು",
        27: "ಇಪ್ಪತ್ತೇಳು",
        28: "ಇಪ್ಪತ್ತೆಂಟು",
        29: "ಇಪ್ಪತ್ತೊಂಬತ್ತು",
        30: "ಮೂವತ್ತು",
        31: "ಮೂವತ್ತೊಂದು",
        32: "ಮೂವತ್ತೆರಡು",
        33: "ಮೂವತ್ತಮೂರು",
        34: "ಮೂವತ್ತನಾಲ್ಕು",
        35: "ಮೂವತ್ತೈದು",
        36: "ಮೂವತ್ತಾರು",
        37: "ಮೂವತ್ತೇಳು",
        38: "ಮೂವತ್ತೆಂಟು",
        39: "ಮೂವತ್ತೊಂಬತ್ತು",
        40: "ನಲವತ್ತು",
        41: "ನಲವತ್ತೊಂದು",
        42: "ನಲವತ್ತೆರಡು",
        43: "ನಲವತ್ತಮೂರು",
        44: "ನಲವತ್ತನಾಲ್ಕು",
        45: "ನಲವತ್ತೈದು",
        46: "ನಲವತ್ತಾರು",
        47: "ನಲವತ್ತೇಳು",
        48: "ನಲವತ್ತೆಂಟು",
        49: "ನಲವತ್ತೊಂಬತ್ತು",
        50: "ಐವತ್ತು",
        51: "ಐವತ್ತೊಂದು",
        52: "ಐವತ್ತೆರಡು",
        53: "ಐವತ್ತಮೂರು",
        54: "ಐವತ್ತನಾಲ್ಕು",
        55: "ಐವತ್ತೈದು",
        56: "ಐವತ್ತಾರು",
        57: "ಐವತ್ತೇಳು",
        58: "ಐವತ್ತೆಂಟು",
        59: "ಐವತ್ತೊಂಬತ್ತು",
        60: "ಅರವತ್ತು",
        61: "ಅರವತ್ತೊಂದು",
        62: "ಅರವತ್ತೆರಡು",
        63: "ಅರವತ್ತಮೂರು",
        64: "ಅರವತ್ತನಾಲ್ಕು",
        65: "ಅರವತ್ತೈದು",
        66: "ಅರವತ್ತಾರು",
        67: "ಅರವತ್ತೇಳು",
        68: "ಅರವತ್ತೆಂಟು",
        69: "ಅರವತ್ತೊಂಬತ್ತು",
        70: "ಎಪ್ಪತ್ತು",
        71: "ಎಪ್ಪತ್ತೊಂದು",
        72: "ಎಪ್ಪತ್ತೆರಡು",
        73: "ಎಪ್ಪತ್ತಮೂರು",
        74: "ಎಪ್ಪತ್ತನಾಲ್ಕು",
        75: "ಎಪ್ಪತ್ತೈದು",
        76: "ಎಪ್ಪತ್ತಾರು",
        77: "ಎಪ್ಪತ್ತೇಳು",
        78: "ಎಪ್ಪತ್ತೆಂಟು",
        79: "ಎಪ್ಪತ್ತೊಂಬತ್ತು",
        80: "ಎಂಭತ್ತು",
        81: "ಎಂಭತ್ತೊಂದು",
        82: "ಎಂಭತ್ತೆರಡು",
        83: "ಎಂಭತ್ತಮೂರು",
        84: "ಎಂಭತ್ತನಾಲ್ಕು",
        85: "ಎಂಭತ್ತೈದು",
        86: "ಎಂಭತ್ತಾರು",
        87: "ಎಂಭತ್ತೇಳು",
        88: "ಎಂಭತ್ತೆಂಟು",
        89: "ಎಂಭತ್ತೊಂಬತ್ತು",
        90: "ತೊಂಬತ್ತು",
        91: "ತೊಂಬತ್ತೊಂದು",
        92: "ತೊಂಬತ್ತೆರಡು",
        93: "ತೊಂಬತ್ತಮೂರು",
        94: "ತೊಂಬತ್ತನಾಲ್ಕು",
        95: "ತೊಂಬತ್ತೈದು",
        96: "ತೊಂಬತ್ತಾರು",
        97: "ತೊಂಬತ್ತೇಳು",
        98: "ತೊಂಬತ್ತೆಂಟು",
        99: "ತೊಂಬತ್ತೊಂಬತ್ತು",
    }

    digit_words = {
        "0": "ಸೊನ್ನೆ",
        "1": "ಒಂದು",
        "2": "ಎರಡು",
        "3": "ಮೂರು",
        "4": "ನಾಲ್ಕು",
        "5": "ಐದು",
        "6": "ಆರು",
        "7": "ಏಳು",
        "8": "ಎಂಟು",
        "9": "ಒಂಬತ್ತು",
    }

    number = float(value)

    if number.is_integer() and 0 <= int(number) <= 99:
        return ones[int(number)]

    integer_part = int(number)
    decimal_part = f"{number:.1f}".split(".")[1]

    if 0 <= integer_part <= 99:
        integer_words = ones[integer_part]
    else:
        integer_words = str(integer_part)

    decimal_word = digit_words[decimal_part[0]]

    return f"{integer_words} ಪಾಯಿಂಟ್ {decimal_word}"

@app.route("/voice/speak", methods=["POST"])
def voice_speak():
    auth_error = login_required_json()
    if auth_error:
        return auth_error

    data = request.get_json(silent=True)
    if not data:
        return jsonify({"success": False, "error": "No data provided."}), 400

    protein, fdn, fda = data.get("Protein"), data.get("FDN"), data.get("FDA")
    language = data.get("language", "hi")

    if protein is None or fdn is None or fda is None:
        return jsonify({
            "success": False,
            "error": "Protein, FDN and FDA are required."
        }), 400

    # Hindi → existing Piper voice
    if language == "hi":
        text = (
            f"आपके चारे में प्रोटीन {float(protein):.1f} प्रतिशत है। "
            f"एफ डी एन {float(fdn):.1f} प्रतिशत और "
            f"एफ डी ए {float(fda):.1f} प्रतिशत है।"
        )

        output_path = f"prediction_{uuid.uuid4().hex}.wav"

        with wave.open(output_path, "wb") as wav_file:
            voice.synthesize_wav(text, wav_file)

        return jsonify({
            "success": True,
            "text": text,
            "audio_file": output_path
        })

    # Kannada → offline MMS TTS
    elif language == "kn":
        protein_kn = number_to_kannada_words(protein)
        fdn_kn = number_to_kannada_words(fdn)
        fda_kn = number_to_kannada_words(fda)

        text = (
    f"ನಿಮ್ಮ ಆಹಾರದಲ್ಲಿ ಪ್ರೋಟೀನ್ {protein_kn} ಶೇಕಡಾ, "
    f"ಎಫ್ ಡಿ ಎನ್ {fdn_kn} ಶೇಕಡಾ ಮತ್ತು "
    f"ಎಫ್ ಡಿ ಎ {fda_kn} ಶೇಕಡಾ ಇದೆ"
)

        inputs = KANNADA_TOKENIZER(text, return_tensors="pt")

        with torch.no_grad():
            output = KANNADA_MODEL(**inputs).waveform

            audio = output.squeeze().cpu().numpy()

            output_path = f"prediction_{uuid.uuid4().hex}.wav"

            scipy.io.wavfile.write(
            output_path,
            KANNADA_MODEL.config.sampling_rate,
            audio
        )

            return jsonify({
            "success": True,
            "text": text,
            "audio_file": output_path
        })

    # Other languages → frontend/browser handles speech
    else:
        return jsonify({
            "success": False,
            "use_browser_tts": True
        })
    
@app.route("/voice/speak-silage", methods=["POST"])
def voice_speak_silage():
    auth_error = login_required_json()
    if auth_error:
        return auth_error

    data = request.get_json(silent=True)
    if not data:
        return jsonify({"success": False, "error": "No data provided."}), 400

    protein, fdn = data.get("Protein"), data.get("FDN")
    mold_prediction = data.get("Mold")
    mold_confidence = data.get("MoldConfidence")
    language = data.get("language", "hi")

    if protein is None or fdn is None or mold_prediction is None:
        return jsonify({
            "success": False,
            "error": "Protein, FDN and Mold result are required."
        }), 400

    # Hindi -> existing Piper voice
    if language == "hi":
        mold_text = (
            "मोल्ड नहीं पाया गया है"
            if mold_prediction == "normal"
            else "मोल्ड पाया गया है"
        )
        confidence_text = (
            f"मोल्ड पहचान का विश्वास "
            f"{float(mold_confidence) * 100:.0f} प्रतिशत है। "
            if mold_confidence is not None
            else ""
        )

        text = (
            f"आपके साइलेज में प्रोटीन {float(protein):.1f} प्रतिशत है। "
            f"एफ डी एन {float(fdn):.1f} प्रतिशत है। "
            f"{mold_text}। {confidence_text}"
        )

        output_path = f"silage_prediction_{uuid.uuid4().hex}.wav"

        with wave.open(output_path, "wb") as wav_file:
            voice.synthesize_wav(text, wav_file)

        return jsonify({
            "success": True,
            "text": text,
            "audio_file": output_path
        })

    # Kannada -> offline MMS TTS
    elif language == "kn":
        mold_text = (
            "ಅಚ್ಚು ಪತ್ತೆಯಾಗಿಲ್ಲ"
            if mold_prediction == "normal"
            else "ಅಚ್ಚು ಪತ್ತೆಯಾಗಿದೆ"
        )

        confidence_text = (
            f"ಅಚ್ಚು ಪತ್ತೆಹಚ್ಚುವಿಕೆಯ ವಿಶ್ವಾಸ "
            f"{float(mold_confidence) * 100:.0f} ಶೇಕಡಾ ಇದೆ. "
            if mold_confidence is not None
            else ""
        )

        text = (
            f"ನಿಮ್ಮ ಸೈಲೇಜ್‌ನಲ್ಲಿ ಪ್ರೋಟೀನ್ {float(protein):.1f} ಶೇಕಡಾ ಇದೆ. "
            f"ಎಫ್ ಡಿ ಎನ್ {float(fdn):.1f} ಶೇಕಡಾ ಇದೆ. "
            f"{mold_text}. {confidence_text}"
        )

        inputs = KANNADA_TOKENIZER(text, return_tensors="pt")

        with torch.no_grad():
            output = KANNADA_MODEL(**inputs).waveform

        audio = output.squeeze().cpu().numpy()
        output_path = f"silage_prediction_{uuid.uuid4().hex}.wav"

        scipy.io.wavfile.write(
            output_path,
            KANNADA_MODEL.config.sampling_rate,
            audio
        )

        return jsonify({
            "success": True,
            "text": text,
            "audio_file": output_path
        })

    # Other languages are text-only in V1.
    return jsonify({
        "success": False,
        "use_browser_tts": False,
        "text_only": True
    })


@app.route("/voice/audio/<filename>")
def voice_audio(filename):
    safe_name = Path(filename).name
    path = Path(safe_name)
    if not path.exists() or path.suffix.lower() != ".wav":
        return jsonify({"success": False, "error": "Audio file not found."}), 404
    return send_file(path, mimetype="audio/wav")


init_db()

if __name__ == "__main__":
    app.run(
    host="0.0.0.0",
    port=5000,
    debug=True,
    ssl_context="adhoc"
)