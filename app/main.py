from tensorflow import keras # type: ignore
from fastapi import FastAPI, Request, Form, Query, HTTPException
from fastapi.responses import PlainTextResponse, HTMLResponse, Response
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException
from fastapi.exception_handlers import http_exception_handler
import os, csv, io
from pathlib import Path
from joblib import load
import numpy as np
import pandas as pd
from datetime import datetime

# Turn on 
# fastapi dev --host 0.0.0.0  --port 8002 app/main.py
# Start server: uvicorn main:app --reload

# Get tensorflow to shutup
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

app = FastAPI(title="Onshore Wind Model Predictions!")

BASE_DIR = Path(__file__).resolve().parent

STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"

templates = Jinja2Templates(directory=TEMPLATES_DIR)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Load ml models
dir = os.path.dirname(__file__)
model_dir = os.path.join(dir, "models")

scaler_x = load(os.path.join(model_dir, "scaler_x.joblib"))
p_lr_speed = load(os.path.join(model_dir, "wind_speed_linear.joblib"))
p_lr_gust = load(os.path.join(model_dir, "wind_gust_linear.joblib"))
p_lr_dir = load(os.path.join(model_dir, "wind_dir_linear.joblib"))
p_lr_onshore = load(os.path.join(model_dir, "onshore_linear.joblib"))

p_lstm_speed = load(os.path.join(model_dir, "wind_speed_lstm.joblib"))
p_lstm_gust = load(os.path.join(model_dir, "wind_gust_lstm.joblib"))
p_lstm_dir = load(os.path.join(model_dir, "wind_dir_lstm.joblib"))
p_lstm_onshore = load(os.path.join(model_dir, "onshore_lstm.joblib"))

@app.exception_handler(HTTPException)
async def not_found(request: Request, exc: HTTPException):
    if exc.status_code == 404:
        return templates.TemplateResponse(request, "404.html", {"request": request, "title": "404", "detail": exc.detail}, exc.status_code)
    return await http_exception_handler(request, exc)

@app.get("/", response_class=HTMLResponse)
def root(request: Request):
    return templates.TemplateResponse(request, "home.html", {"request": request})

@app.get("/robots.txt", response_class=PlainTextResponse, include_in_schema=False)
def robots_txt():
    return """\
User-agent: *

Allow: /

"""


@app.get("/weather", response_class=HTMLResponse)
def weather(request: Request):
    return templates.TemplateResponse(request, "weather.html", {"request": request, "active_page": "weather"})

@app.get("/models", response_class=HTMLResponse)
def models(request: Request):
    return templates.TemplateResponse(request, "models.html", {"request": request, "active_page": "models"})

@app.get("/results", response_class=HTMLResponse)
def results(request: Request):
    return templates.TemplateResponse(request, "results.html", {"request": request, "active_page": "results"})

@app.get("/south-barnegat", response_class=HTMLResponse)
def south_barnegat(request: Request):
    return templates.TemplateResponse(request, "south-barnegat.html", {"request": request, "active_page": "south-barnegat"})

@app.get("/replay", response_class=HTMLResponse)
def historical_replay(request: Request, index: int = Query(default=0, ge=0)):
    csv_path = STATIC_DIR / "data" / "all_predictions.csv"
    if not csv_path.exists():
        return templates.TemplateResponse(request, "replay.html", {"active_page": "replay", "error": "Historical Replay data is not available yet."})

    df = pd.read_csv(csv_path)

    df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d %H:%M:%S")

    numeric_columns = [
        "wind_speed_pred_linear",
        "wind_gust_pred_linear",
        "onshore_pred_direction",
        "wind_direction_pred_naive",
        "Wind Speed (A)",
        "Gusting",
        "Direction (A)",
        "Onshore",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=["Date"] + numeric_columns)

    # Keep only bins and binary flags.
    valid_rows = (df["wind_direction_pred_naive"].isin(range(16)) & df["Direction (A)"].isin(range(16)) & df["onshore_pred_direction"].isin([0, 1]) & df["Onshore"].isin([0, 1]))

    df = (df.loc[valid_rows].sort_values("Date").reset_index(drop=True))

    if df.empty:
        return templates.TemplateResponse(request, "replay.html", {"active_page": "replay", "error": "No historical forcasts are available."})

    index = min(index, len(df) - 1)
    row = df.iloc[index]

    compass = [
        "N", "NNE", "NE", "ENE",
        "E", "ESE", "SE", "SSE",
        "S", "SSW", "SW", "WSW",
        "W", "WNW", "NW", "NNW",
    ]

    pred_dir_bin = int(row["wind_direction_pred_naive"])
    actual_dir_bin = int(row["Direction (A)"])
    pred_onshore = int(row["onshore_pred_direction"])
    actual_onshore = int(row["Onshore"])

    forecast = {
        "date": row["Date"].strftime("%Y-%m-%d %H:%M:%S"),
        "pred_speed": float(row["wind_speed_pred_linear"]),
        "actual_speed": row["Wind Speed (A)"],
        "pred_gust": float(row["wind_gust_pred_linear"]),
        "actual_gust": row["Gusting"],
        "pred_dir": pred_dir_bin * 22.5,
        "pred_dir_label": compass[pred_dir_bin],
        "actual_dir": actual_dir_bin * 22.5,
        "actual_dir_label": compass[actual_dir_bin],
        "pred_onshore": "Yes" if pred_onshore else "No",
        "actual_onshore": "Yes" if actual_onshore else "No"
    }

    # get maes and get direction and onshore too.
    forecast["speed_error"] = round(abs(forecast["pred_speed"] - forecast["actual_speed"]), 2)
    forecast["gust_error"] = round(abs(forecast["pred_gust"] - forecast["actual_gust"]), 2)
    forecast["dir_error"] = abs((forecast["pred_dir"] - forecast["actual_dir"] + 180) % 360 - 180)
    forecast["onshore_match"] = ("Correct" if pred_onshore == actual_onshore else "Incorrect")

    return templates.TemplateResponse(request, "replay.html", {"active_page": "replay", "forecast": forecast, "index": index, "total": len(df)})

@app.post("/south-barnegat")
def south_barnegat_input(request: Request, model: str = Form(), observed_time: str = Form(), mainland_temp: float = Form(), humidity: float = Form(), wind_dir: str = Form(), wind_speed: float = Form(), wind_gust: float = Form(), pressure: float = Form(), precipitation: float = Form(), salinity: float = Form(), lbi_temp: float = Form(), bay_temp: float = Form(), ocean_temp: float = Form(), air_in_celsius: bool = Form(), water_in_celsius: bool = Form()):
    compass = [
        "N","NNE","NE","ENE",
        "E","ESE","SE","SSE",
        "S","SSW","SW","WSW",
        "W","WNW","NW","NNW"
    ]

    direction_map = {label: i for i, label in enumerate(compass)}
    onshore_bins = [8, 7, 6, 4, 3, 2, 1]

    # Beaufort Scaledd
        beaufort = {
            "Calm": {
                "Force": 0,
                "mph": (0, 1),
                "Sea": "Sea like a mirror.",
                "Land": "Calm; smoke rises vertically.",
            },
            "Light Air": {
                "Force": 1,
                "mph": (1, 3),
                "Sea": "Ripples with the appearance of scales are formed, but without foam crests.",
                "Land": "Direction of wind shown by smoke drift, but not by wind vanes.",
            },
            "Light Breeze": {
                "Force": 2,
                "mph": (4, 7),
                "Sea": "Small wavelets, still short, but more pronounced. Crests have a glassy appearance and do not break.",
                "Land": "Wind felt on face; leaves rustle; ordinary vanes moved by wind.",
            },
            "Gentle Breeze": {
                "Force": 3,
                "mph": (8, 12),
                "Sea": "Large wavelets. Crests begin to break. Foam of glassy appearance. Perhaps scattered white horses.",
                "Land": "Leaves and small twigs in constant motion; wind extends light flag.",
            },
            "Moderate Breeze": {
                "Force": 4,
                "mph": (13, 18),
                "Sea": "Small waves, becoming larger; fairly frequent white horses.",
                "Land": "Raises dust and loose paper; small branches are moved.",
            },
            "Fresh Breeze": {
                "Force": 5,
                "mph": (19, 24),
                "Sea": "Moderate waves, taking a more pronounced long form; many white horses are formed.",
                "Land": "Small trees in leaf begin to sway; crested wavelets form on inland waters.",
            },
            "Strong Breeze": {
                "Force": 6,
                "mph": (25, 31),
                "Sea": "Large waves begin to form; the white foam crests are more extensive everywhere.",
                "Land": "Large branches in motion; whistling heard in telegraph wires; umbrellas used with difficulty.",
            },
            "Near Gale": {
                "Force": 7,
                "mph": (32, 38),
                "Sea": "Sea heaps up and white foam from breaking waves begins to be blown in streaks along the direction of the wind.",
                "Land": "Whole trees in motion; inconvenience felt when walking against the wind.",
            },
            "Gale": {
                "Force": 8,
                "mph": (39, 46),
                "Sea": "Moderately high waves of greater length; edges of crests begin to break into spindrift. The foam is blown in well-marked streaks along the direction of the wind.",
                "Land": "Breaks twigs off trees; generally impedes progress.",
            },
            "Severe Gale": {
                "Force": 9,
                "mph": (47, 54),
                "Sea": "High waves. Dense streaks of foam along the direction of the wind. Crests of waves begin to topple, tumble and roll over. Spray may affect visibility.",
                "Land": "Slight structural damage occurs (chimney-pots and slates removed).",
            },
            "Storm": {
                "Force": 10,
                "mph": (55, 63),
                "Sea": "Very high waves with long overhanging crests. The resulting foam, in great patches, is blown in dense white streaks along the direction of the wind. On the whole the surface of the sea takes on a white appearance. The tumbling of the sea becomes heavy and shock-like. Visibility affected.",
                "Land": "Seldom experienced inland; trees uprooted; considerable structural damage occurs.",
            },
            "Violent Storm": {
                "Force": 11,
                "mph": (64, 72),
                "Sea": "Exceptionally high waves (small and medium-size ships might be for a time lost to view behind the waves). The sea is completely covered with long white patches of foam lying along the direction of the wind. Everywhere the edges of the wave crests are blown into froth. Visibility affected.",
                "Land": "Very rarely experienced; accompanied by wide-spread damage.",
            },
            "Hurricane": {
                "Force": 12,
                "mph": (73, 83),
                "Sea": "The air is filled with foam and spray. Sea completely white with driving spray; visibility very seriously affected.",
                "Land": "See Saffir-Simpson Hurricane Scale: https://www.weather.gov/mfl/saffirsimpson",
            },
        }

    def bin_to_degrees(bin):
        return float(bin) * 22.5 % 360

    def degrees_to_label(degrees): # categorize based on cloest label
        shifted = (degrees % 360) + 11.25
        index = int(shifted // 22.5) % len(compass) 
        return compass[index]

    if air_in_celsius is False:
        mainland_temp = round((mainland_temp - 32) * 5.0 / 9.0, 2)
        lbi_temp = round((lbi_temp - 32) * 5.0/9.0, 2)
    if water_in_celsius is False:
        ocean_temp = round((ocean_temp - 32) * 5.0/9.0, 2)
        bay_temp = round((bay_temp - 32) * 5.0/9.0, 2)

    # Map direction convert.
    wind_dir_bin = direction_map[wind_dir]

    # Naive
    def derived_onshore(dir):
        onshore_degrees = [8, 7, 6, 4, 3, 2, 1]
        onshore_flag = 0
        if dir in onshore_degrees:
            onshore_flag = 1
        return onshore_flag

    print("Variables Recieved")

    #rounding
    mainland_temp = round(mainland_temp, 2)
    humidity = round(humidity, 2)
    wind_speed = round(wind_speed, 2)
    wind_gust = round(wind_gust, 2)
    pressure = round(pressure, 2)
    precipitation = round(precipitation, 2)
    bay_temp = round(bay_temp, 2)
    salinity = round(salinity, 2)
    lbi_temp = round(lbi_temp, 2)
    ocean_temp = round(ocean_temp, 2)
    upwelling_flag = 0
    onshore_flag = derived_onshore(wind_dir_bin)

    # Linear predictions
    def lr_wind():
        # Input data into one array
        data = np.array([
            mainland_temp,
            humidity,
            wind_dir_bin,
            wind_gust,
            pressure,
            precipitation,
            bay_temp,
            salinity,
            lbi_temp,
            ocean_temp,
            onshore_flag,
            upwelling_flag,
        ]).reshape(1, -1)

        scaledx = scaler_x.transform(data)

        # Predict wind
        lr_scaled_wind = p_lr_speed.predict(scaledx)
        lr_wind_pred = float(lr_scaled_wind.squeeze())
        lr_wind_pred = np.maximum(lr_wind_pred, 0.0)
        return np.round(lr_wind_pred, 2)

    def lr_gust():
        # Input into another array
        data = np.array([
            mainland_temp,
            humidity,
            wind_dir_bin,
            wind_speed,
            pressure,
            precipitation,
            bay_temp,
            salinity,
            lbi_temp,
            ocean_temp,
            onshore_flag,
            upwelling_flag,
        ]).reshape(1, -1)

        scaledx = scaler_x.transform(data)

        # predict wind gust
        lr_scaled_gust = p_lr_gust.predict(scaledx)
        lr_gust_pred = float(lr_scaled_gust.squeeze())
        lr_gust_pred = np.maximum(lr_gust_pred, 0.0)
        return np.round(lr_gust_pred, 2)

    def lr_dir():
        data = np.array([
            mainland_temp,
            humidity,
            wind_speed,
            wind_gust,
            pressure,
            precipitation,
            bay_temp,
            salinity,
            lbi_temp,
            ocean_temp,
            onshore_flag,
            upwelling_flag,
        ]).reshape(1, -1)

        scaledx = scaler_x.transform(data)

        #predict
        lr_scaled_dir = p_lr_dir.predict(scaledx)
        lr_dir_pred = float(lr_scaled_dir.squeeze())
        lr_dir_pred = np.maximum(lr_dir_pred, 0.0)
        return np.round(lr_dir_pred, 2)
    
    def lr_onshore():
        data = np.array([
            mainland_temp,
            humidity,
            wind_dir_bin,
            wind_speed,
            wind_gust,
            pressure,
            precipitation,
            bay_temp,
            salinity,
            lbi_temp,
            ocean_temp,
            upwelling_flag
        ]).reshape(1, -1)

        scaledx = scaler_x.transform(data)
        # predict
        lr_scaled_onshore = p_lr_onshore.predict(scaledx)
        lr_onshore_pred = float(lr_scaled_onshore.squeeze())
        return np.round(lr_onshore_pred)

    # LSTM
    def lstm_wind():
        data = np.array([
            mainland_temp,
            humidity,
            wind_gust,
            wind_dir_bin,
            pressure,
            precipitation,
            bay_temp,
            salinity,
            lbi_temp,
            ocean_temp,
            onshore_flag,
            upwelling_flag
        ]).reshape(1, -1)

        scaled_wind = scaler_x.transform(data)
        # Predict
        scaled_wind = p_lstm_speed.predict(scaled_wind)
        scaled_wind = float(scaled_wind.squeeze())
        return np.round(scaled_wind)

    def lstm_gust():
        data = np.array([
            mainland_temp,
            humidity,
            wind_speed,
            wind_dir_bin,
            pressure,
            precipitation,
            bay_temp,
            salinity,
            lbi_temp,
            ocean_temp,
            onshore_flag,
            upwelling_flag
        ]).reshape(1, -1)

        scaled_gust = scaler_x.transform(data)
        scaled_gust = p_lstm_gust.predict(scaled_gust)
        scaled_gust = float(scaled_gust.squeeze())
        return np.round(scaled_gust)

    def lstm_dir():
        data = np.array([
            mainland_temp,
            humidity,
            wind_speed,
            wind_gust,
            pressure,
            precipitation,
            bay_temp,
            salinity,
            lbi_temp,
            ocean_temp,
            onshore_flag,
            upwelling_flag,
        ]).reshape(1, -1)

        scaled_dir = scaler_x.transform(data)
        pred_dir = p_lstm_dir.predict(scaled_dir)
        pred_dir = float(pred_dir.squeeze())
        return np.round(pred_dir)

    def lstm_onshore():
        data = np.array([
            mainland_temp,
            humidity,
            wind_speed,
            wind_gust,
            wind_dir_bin,
            pressure,
            precipitation,
            bay_temp,
            salinity,
            lbi_temp,
            ocean_temp,
            upwelling_flag
        ]).reshape(1, -1)

        scaled_onshore = scaler_x.transform(data)
        pred_onshore = p_lstm_onshore.predict(scaled_onshore)
        pred_onshore = float(pred_onshore.squeeze())
        return np.round(pred_onshore)
    
    if model == "lr":
        wind_pred = lr_wind()
        gust_pred = lr_gust()
        dir_pred = lr_dir()
        onshore_pred = lr_onshore()

    elif model == "lstm":
        wind_pred = lstm_wind()
        gust_pred = lstm_gust()
        dir_pred = lstm_dir()
        onshore_pred = lstm_onshore()

    elif model == "naive":
        wind_pred = wind_speed
        gust_pred = wind_gust
        dir_pred = wind_dir_bin
        onshore_pred = derived_onshore(wind_dir_bin)

    else: # Default 
        wind_pred = lr_wind
        gust_pred = lr_gust
        dir_pred = wind_dir_bin
        onshore_flag = derived_onshore(wind_dir_bin)

    dir_pred = float(np.clip(float(dir_pred), 0, 15))
    onshore_pred = int(np.clip(round(float(onshore_pred)), 0, 1))

    direction_deg = round(bin_to_degrees(dir_pred), 1)
    direction_label = degrees_to_label(direction_deg)

    onshore_text = "Yes!" if onshore_pred == 1 else "No"

    def beaufort_from_mph(speed):
        speed = max(speed, 0)
        match = None
        for name, info in beaufort.items():
            if speed >= info["mph"][0]:
                match = name
            else: break
        return match, beaufort[match]

    match, beaufort = beaufort_from_mph(wind_pred)

    data = {
        "wind_pred": wind_pred,
        "gust_pred": gust_pred,
        "direction": {"degree": direction_deg, "label": direction_label},
        "onshore": onshore_text,
        "decription": match,
        "beaufort_scale": beaufort["Force"],
        "sea": beaufort["Sea"],
        "land": beaufort["Land"],   
    }
    print(data)

    # CSV
    datafields = {
        "observed_time": observed_time,
        "mainland_air_temp (c)": mainland_temp,
        "humidity (%)": humidity,
        "wind_dir_label": direction_label,
        "wind_dir_angle": direction_deg,
        "wind_speed (mph)": wind_speed,
        "wind_gust (mph)": wind_gust,
        "atmospheric_pressure (inHg)": pressure,
        "precipitation (in)": precipitation,
        "lbi_air_temp (c)": lbi_temp,
        "bay_temp (c)": bay_temp,
        "bay_salinity (ppt)": salinity,
        "ocean_temp (c)": ocean_temp,
        "pred_wind_speed (mph)": wind_pred,
        "pred_wind_gust": gust_pred,
        "pred_dir_label": direction_label,
        "pred_dir_angle": direction_deg,
        "onshore": onshore_text,
        "wind_decription": match,
        "beafort_scale": beaufort["Force"],
        "sea_description": beaufort["Sea"],
        "land_description": beaufort["Land"],   
    }

    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(datafields.keys()))
    writer.writeheader()
    writer.writerow(datafields)

    csv_text = output.getvalue()
    output.close()

    # safe filename
    filename = f"south_barnegat_bay_predictions_{observed_time}.csv"
    filename = filename.replace(" ", "_")

    headers = {"Content-Disposition": f'attachment; filename="{filename}"'}


    return templates.TemplateResponse(request, "south-barnegat.html", {"request": request, "data": data, "model": model, "active_page": "south-barnegat", "csv_text": csv_text, "csv_filename": filename})