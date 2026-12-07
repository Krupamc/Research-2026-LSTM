from fastapi import FastAPI, Request, Form, Query, HTTPException
from fastapi.responses import PlainTextResponse, HTMLResponse, Response
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException
from fastapi.exception_handlers import http_exception_handler
import os, csv, io, requests
from pathlib import Path
from joblib import load
import numpy as np
import pandas as pd
from datetime import datetime
from time import monotonic

# Turn on 
# fastapi dev --host 0.0.0.0  --port 8002 app/main.py
# Start server: uvicorn main:app --reload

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
Deny: /api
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
    return templates.TemplateResponse(request, "south-barnegat.html", {"request": request, "weather": weather_api(), "buoy": buoy_api(), "active_page": "south-barnegat"})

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
        "Land": "Hurricane-force winds. See Saffir-Simpson Hurricane Scale: https://www.weather.gov/mfl/saffirsimpson",
    },
}

def bin_to_degrees(bin):
    return float(bin) * 22.5 % 360

def degrees_to_label(degrees): # categorize based on cloest label
    if degrees is None:
        return None
    shifted = (degrees % 360) + 11.25
    index = int(shifted // 22.5) % len(compass) 
    return compass[index]
def f_to_c(temp):
    return round((temp - 32) * 5.0 /9.0, 2)
# precict with any # of features
def predict(model, *features):
    x = scaler_x.transform(np.array(features, dtype=float).reshape(1, -1))
    return float(model.predict(x).squeeze())

@app.post("/south-barnegat")
def south_barnegat_input(request: Request, model: str = Form(), observed_time: str = Form(), mainland_temp: float = Form(), humidity: float = Form(), wind_dir: str = Form(), wind_speed: float = Form(), wind_gust: float = Form(), pressure: float = Form(), precipitation: float = Form(), salinity: float = Form(), lbi_temp: float = Form(), bay_temp: float = Form(), ocean_temp: float = Form(), air_in_celsius: bool = Form(), water_in_celsius: bool = Form()):
    # convert
    if air_in_celsius is False:
        mainland_temp = f_to_c(mainland_temp)
        lbi_temp = f_to_c(lbi_temp)
    if water_in_celsius is False:
        ocean_temp = f_to_c(ocean_temp)
        bay_temp = f_to_c(bay_temp)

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

    # Map direction convert.
    wind_dir_bin = direction_map[wind_dir]
    onshore_input = int(wind_dir_bin in onshore_bins)

    # Naive
    def derived_onshore(dir):
        onshore_degrees = [8, 7, 6, 4, 3, 2, 1]
        onshore_flag = 0
        if dir in onshore_degrees:
            onshore_flag = 1
        return onshore_flag

    print("Variables Recieved")

    if model == "naive":
        wind_pred = wind_speed
        gust_pred = wind_gust
        dir_pred = wind_dir_bin
        onshore_pred = derived_onshore(wind_dir_bin)
        print("Naive")

    else:
        wind_pred = round(max(predict(
            p_lr_speed, mainland_temp, humidity, wind_dir_bin, wind_gust,
            pressure, precipitation, bay_temp, salinity, lbi_temp, ocean_temp, onshore_input, upwelling_flag
        ), 0.0), 2)

        gust_pred = round(max(predict(
            p_lr_gust, mainland_temp, humidity, wind_dir_bin, wind_speed,
            pressure, precipitation, bay_temp, salinity, lbi_temp, ocean_temp, onshore_input, upwelling_flag
        ), 0.0), 2)

        if model == "lr":
            dir_pred = predict(
                p_lr_dir, mainland_temp, humidity, wind_speed, wind_gust,
                pressure, precipitation, bay_temp, salinity, lbi_temp, ocean_temp, onshore_input, upwelling_flag
            )

            onshore_pred = predict(
                p_lr_onshore, mainland_temp, humidity, wind_dir_bin, wind_speed, 
                wind_gust, pressure, precipitation, bay_temp, salinity, lbi_temp, ocean_temp, upwelling_flag
            )
            print("LR")
        else:
            dir_pred = wind_dir_bin
            onshore_pred = onshore_input
            print("Default")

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

    beaufort_name, beaufort_info = beaufort_from_mph(wind_pred)

    data = {
        "wind_pred": wind_pred,
        "gust_pred": gust_pred,
        "direction": {"degree": direction_deg, "label": direction_label},
        "onshore": onshore_text,
        "decription": beaufort_name,
        "beaufort_scale": beaufort_info["Force"],
        "sea": beaufort_info["Sea"],
        "land": beaufort_info["Land"],   
    }
    print(data)

    if model == "naive":
        model = "Naive Persistence"
    elif model == "lr":
        model = "Linear Regression"
    else: model = "Default"

    # CSV
    datafields = {
        "observed_time": observed_time,
        "model": "Naive Persistence" if model == "Naive" "Linear Regression" else model == "Lr",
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
        "wind_decription": beaufort_name,
        "beafort_scale": beaufort_info["Force"],
        "sea_description": beaufort_info["Sea"],
        "land_description": beaufort_info["Land"],   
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

# Weather Cache
_weather_cache = {
    "expires": 0,
    "data": None
}
_buoy_cache = {
    "expires": 0,
    "data": None
}

def obs_value(props, key):
    return (props.get(key) or {}).get("value")
def kmh_to_mph(v):  
    return None if v is None else round(v / 1.609344, 2)
def pa_to_inhg(v):  
    return None if v is None else round(v * 0.00029530, 2)
def mm_to_in(v):    
    return None if v is None else round(v / 25.4, 2)

@app.get("/api/weather/land")
def weather_api():  
    weather_station = "KWRI"
    headers = {
        "User-Agent": "https://onshore.krupamlab.com (krupam@krupamlab.com)",
        "Accept": "application/json"
    }

    if monotonic() < _weather_cache["expires"]:
        return _weather_cache["data"]

    try:
        response = requests.get(f"https://api.weather.gov/stations/{weather_station}/observations/latest?require_qc=false", headers=headers, timeout=5)
        response.raise_for_status()

    except (requests.RequestException, ValueError):
        return _weather_cache["data"]

    props = response.json()["properties"]

    # convert 
    wind_direction = (props.get("windDirection") or {}).get("value")
    props["windDirection"] = {"value": degrees_to_label(wind_direction) if wind_direction is not None else None}

    props["windSpeed"]["value"] = kmh_to_mph(obs_value(props, "windSpeed"))
    props["windGust"]["value"] = kmh_to_mph(obs_value(props, "windGust"))
    props["seaLevelPressure"]["value"] = pa_to_inhg(obs_value(props, "seaLevelPressure"))
    props["precipitationLastHour"]["value"] = mm_to_in(obs_value(props, "precipitationLastHour"))
    
    return props

@app.get("/api/weather/buoy")
def buoy_api():  
    weather_station = "44091"
    headers = {
        "User-Agent": "https://onshore.krupamlab.com (krupam@krupamlab.com)",
        "Accept": "application/json"
    }

    if monotonic() < _buoy_cache["expires"]:
        return _buoy_cache["data"]

    try:
        response = requests.get(f"https://api.weather.gov/stations/{weather_station}/observations/latest?require_qc=false", headers=headers, timeout=5)
        response.raise_for_status()

    except (requests.RequestException, ValueError):
        return _buoy_cache["data"]

    data = response.json()["properties"]
    return(data)