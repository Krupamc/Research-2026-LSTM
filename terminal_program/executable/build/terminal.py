from joblib import dump, load
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
from sklearn.linear_model import LinearRegression
from datetime import datetime
import time, sys
import os
import pandas as pd
import numpy as np

#create variables for loading screen
def bouncing_bar():
    width = 20
    pos = 0
    direction = 1

    for _ in range(20):  # number of animation steps
        bar = [" "] * width
        bar[pos] = "#"
        sys.stdout.write("\r[" + "".join(bar) + "]")
        sys.stdout.flush()
        time.sleep(0.01)

        pos += direction
        if pos == 0 or pos == width - 1:
            direction *= -1
    print()

print()
print("\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n")
print("South Barnegat Bay Onshore Wind Model Prediction with the Use of Long Short-Term Memory Neural Networks - Terminal Program for Real-Time Predictions\n")
print("Written by Krupam \nWritten in Python 3.11.14\n")

while True:
    reply = input("------Press Enter to continue-----").strip().lower()
    if reply in (""):
        break
    print("-----Please press enter to continue-----")
print()
print()
print()

print("Damp South and Western onshore winds initiate the summertime event known as upwelling.\nUpwelling in small, localized areas like Barnegat Bay has a significant impact on bay temperature, creating a large land-sea temperature difference.\nThis difference can lead to harsh and fast onshore breezes that can “swamp” small watercraft. This study uses an LSTM, a deep learning neural network,\nto predict these large gusts, along with Naive and Linear Regression algorithms to verify its effectiveness. To utilize these models, thirteen variables\nwere collected on an hourly basis for June-August. Once the models were created and trained, the mean absolute error was calculated for each of the\nmodels as a comparison. Shockingly, it seemed that Linear Regressions and Naive models performed marginally better than the LSTM, which had collapsed to\npredicting a value close to the mean in almost all tests. Accurate wind speeds and direction were still predicted, as the hypothesis says, just with\ndifferent models. With the rarity of upwelling events and their spontaneity, it’s a wonder that the models could predict them in any way.\n")

while True:
    reply = input("------Press Enter to continue-----").strip().lower()
    if reply in (""):
        break
    print("-----Please press enter to continue-----")
print()
print()
print()

print("-----Hello! Welcome to terminal.py!-----")
print("-----I would like to thank for taking time to use my predition model for Barnegat Bay!-----")
print("-----If you encounter any problems, please let me know!------")
print("-----(This model is only trained for summer (June-August) and will not perform if given data outside this period)-----")
print()

while True:
    reply = input("------Press Enter to continue-----").strip().lower()
    if reply in (""):
        break
    print("-----Please press enter to continue-----")
print()
print()
print()

print("-----This program will ask for the weather conditions, and predict the next hour for you and save the results in a results file-----")


print("-----Several times you may be asked 'Yes' or 'No' questions and reply with (y/n) in the terminal-----")
print()
print()
print()
while True:
    reply = input("------Are you ready to start? (You have no choice in this one :D)-----").strip().lower()
    if reply in ("y"):
        break
    print("-----Please enter 'y' to continue-----")
bouncing_bar()
print()


#Get all variables
print("-----Please keep water temperature in the same unit (C or F) and air temperature in the same unit (C or F)-----")
print()
print("-----Please enter the following variables from the Stafford Weather Station-----")
print()
while True:
    try:
        data_main_air_temp = float(input("------What is the current air temperature? (C or F)-----"))
        break
    except ValueError:
        print()
        print("-----Please enter a valid number (like 23 or 23.5)-----")
        print()

bouncing_bar()
while True:
    try:
        data_humidity_per = float(input("------What is the current humidity percentage?-----"))
        break
    except ValueError:
        print()
        print("-----Please enter a valid number (like 23 or 23.5)-----")
        print()

bouncing_bar()

#replace the direction column with the corresponding degree values
direction_map = {'N': 0,'NNE': 1,'NE': 2,'ENE': 3,'E': 4,'ESE': 5,'SE': 6,'SSE': 7,
            'S': 8,'SSW': 9,'SW': 10,'WSW': 11,'W': 12,'WNW': 13,'NW': 14,'NNW': 15
        }

while True:
    data_wind_direction = (input("------What is the current wind direction in characters (ex. N, SE, NNE)?-----"))
    data_wind_direction = data_wind_direction.strip().upper()
    bouncing_bar()
    if data_wind_direction not in direction_map:
        print("Unknown direction, please enter one of:", ", ".join(direction_map.keys()))
    else:
        data_wind_direction = direction_map[data_wind_direction]
        break
    


direction_deg = data_wind_direction

#Convert to degrees
allowed_dirs_deg = np.array([
    0, 22.5, 45, 67.5, 90, 112.5, 135, 157.5,
    180, 202.5, 225, 247.5, 270, 292.5, 315, 337.5
])

direction_deg = allowed_dirs_deg[direction_deg]

#Convert to cardinal directions
direction_label = data_wind_direction
compass = [
    "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"
]

direction_label = compass[direction_label]




#Get variables continued
while True:
    try:
        data_wind_speed = float(input("------What is the current wind speed in mph?-----"))
        break
    except ValueError:
        print()
        print("-----Please enter a valid number (like 23 or 23.5)-----")
        print()

bouncing_bar()

while True:
    try:
        data_gusting = float(input("------What is the current gusting (max wind speed) in mph?-----"))
        break
    except ValueError:
        print("-----Please enter a valid number (like 23 or 23.5)-----")

bouncing_bar()

while True:
    try:
        data_pressure = float(input("------What is the current atmospheric pressure in IN?-----"))
        break
    except ValueError:
        print()
        print("-----Please enter a valid number (like 23 or 23.5)-----")
        print()

bouncing_bar()

while True:
    try:
        data_rainfall = float(input("------What is the current rainfall in inches?-----"))
        break
    except ValueError:
        print()
        print("-----Please enter a valid number (like 23 or 23.5)-----")
        print()

bouncing_bar()

print("-----Please enter the following variables from the nearby water body or the NJDEP MB_01 Buoy-----")

while True:
    try:
        data_bay_temp = float(input("------What is the current bay temperature in degrees (C or F)?-----"))
        break
    except ValueError:
        print()
        print("-----Please enter a valid number (like 23 or 23.5)-----")
        print()

bouncing_bar()

while True:
    try:
        data_salinity = float(input("------What is the current salinity in ppt?-----"))
        break
    except ValueError:
        print()
        print("-----Please enter a valid number (like 23 or 23.5)-----")
        print()

bouncing_bar()

print("-----Please enter the following variables from the SCYC Weather Station-----")

while True:
    try:
        data_lbi_temp = float(input("------What is the current LBI temperature in degrees (C or F)?-----"))
        break
    except ValueError:
        print()
        print("-----Please enter a valid number (like 23 or 23.5)-----")
        print()

bouncing_bar()

print("-----Please enter the following variables from the NDBC Station 44091-----")

while True:
    try:
        data_ocean_temp = float(input("------What is the current ocean temperature in degrees (C or F)?-----"))
        break
    except ValueError:
        print()
        print("-----Please enter a valid number (like 23 or 23.5)-----")
        print()

bouncing_bar()

#make sure values are in celsius
while True:
    reply = input("-----Are your Air Temperatures in Celsius (y/n)?").strip().lower()
    if reply in ("y", "n"):
        break
    print("-----Please enter 'y' or 'n'-----")
    
if reply=='n':
    #convert to Celsius
    data_main_air_temp = round((data_main_air_temp-32) * 5.0/9.0, 1)
    data_lbi_temp = round((data_lbi_temp  -32) * 5.0/9.0, 1)
    print("-----Converted air temperatures from Fahrenheit to Celsius...-----")
    bouncing_bar()
    
else:
    print("-----Thanks! Less work for me-----")

reply = input("-----Are your Water Temperatures in Celsius (y/n)?").strip().lower()
if reply=='n':
    #convert to Celsius
    data_ocean_temp = round((data_ocean_temp-32) * 5.0/9.0, 1)
    data_bay_temp = round((data_bay_temp-32) * 5.0/9.0, 1)
    print("-----Converted water temperatures from Fahrenheit to Celsius...-----")
    bouncing_bar()

else:
    print("-----Thanks! Less work for me-----")

#round all of the columns
data_main_air_temp = round(data_main_air_temp, 1)
data_humidity_per = round(data_humidity_per, 1)
data_wind_speed = round(data_wind_speed, 1)
data_gusting = round(data_gusting, 1)
data_pressure = round(data_pressure, 2)
data_rainfall = round(data_rainfall, 2)
data_bay_temp = round(data_bay_temp, 2)
data_salinity = round(data_salinity, 2)
data_lbi_temp = round(data_lbi_temp, 1)
data_ocean_temp = round(data_ocean_temp, 1)
print("-----Loading...-----")
bouncing_bar()

#determines if its a onshore breeze and adds a new column for it
onshore_degrees = [8, 6, 7, 4, 3, 2, 1]
if data_wind_direction in onshore_degrees:
    data_onshore_flag = 1
else:
    data_onshore_flag = 0  

print("-----Determined if it's an Onshore Breeze...------")
bouncing_bar()

if data_onshore_flag == 1:
    print("-----It's an Onshore Breeze!-----")
else:    
    print("-----It's not an Onshore Breeze!-----")
bouncing_bar()

#No upwelling can be predicted
print("-----No upwelling can be predicted for only one hour of data-----")
data_upwelling_flag = 0
bouncing_bar()

#saves all input data into one Numpy array
dataset = np.array([
    data_main_air_temp,
    data_humidity_per,
    data_wind_direction,
    #data_wind_speed,
    data_gusting,
    data_pressure,
    data_rainfall,
    data_bay_temp,
    data_salinity,
    data_lbi_temp,
    data_ocean_temp,
    data_onshore_flag,
    data_upwelling_flag,
])
print("-----Loading 1/4...-----")
dataset = dataset.reshape(1, -1)
bouncing_bar()

#Scaler
scaler_x = load("models/scaler_x.joblib")
scaledx = scaler_x.transform(dataset)
print("-----Loading 2/4...-----")
bouncing_bar()

#Open the model
reg_speed = load("models/wind_speed_linear.joblib")
print("-----Loading 3/4...-----")
bouncing_bar()

#Predict
speed_pred_lr = reg_speed.predict(scaledx)
speed_pred_lr = float(speed_pred_lr.squeeze())
speed_pred_lr = np.maximum(speed_pred_lr, 0.0)
speed_pred_lr = np.round(speed_pred_lr, 1)
print("-----Loading 4/4...-----")
bouncing_bar()
print("-----Predicted Wind Speed!-----")
bouncing_bar()

#saves all input data into one Numpy array
dataset = np.array([
    data_main_air_temp,
    data_humidity_per,
    data_wind_direction,
    data_wind_speed,
    #data_gusting,
    data_pressure,
    data_rainfall,
    data_bay_temp,
    data_salinity,
    data_lbi_temp,
    data_ocean_temp,
    data_onshore_flag,
    data_upwelling_flag,
])
print("-----Loading 1/4...-----")
dataset = dataset.reshape(1, -1)
bouncing_bar()

#Scaler
scaledx = scaler_x.transform(dataset)
print("-----Loading 2/4...-----")
bouncing_bar()

#Open the model
reg_gust = load("models/wind_gust_linear.joblib")
print("-----Loading 3/4...-----")
bouncing_bar()

#Predict
gust_pred_lr = reg_gust.predict(scaledx)
gust_pred_lr = float(gust_pred_lr.squeeze())
gust_pred_lr = np.maximum(gust_pred_lr, 0.0)
gust_pred_lr = np.round(gust_pred_lr, 1)
print("-----Loading 4/4...-----")
bouncing_bar()
print("-----Predicted Wind Gust Speed!-----")
bouncing_bar()

direction_pred = data_wind_direction
print("-----Loading 1/3...-----")
bouncing_bar()

#Convert to degrees
allowed_dirs_deg = np.array([
    0, 22.5, 45, 67.5, 90, 112.5, 135, 157.5,
    180, 202.5, 225, 247.5, 270, 292.5, 315, 337.5
])
direction_pred_deg = allowed_dirs_deg[direction_pred]
print("-----Loading 2/3...-----")
bouncing_bar()

#Convert to cardinal directions
direction_pred_label = data_wind_direction
compass = [
    "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"
]
direction_pred_label = compass[direction_pred_label]
print("-----Loading 3/3...-----")
bouncing_bar()
print("-----Predicted Wind Direction!-----")
bouncing_bar()

#Onshore from direction
print("-----Loading 1/2...-----")
bouncing_bar()

onshore_bins = [8, 6, 7, 4, 3, 2, 1]

if data_wind_direction in onshore_bins:
    onshore_pred_flag = 1
else:
    onshore_pred_flag = 0

print("-----Loading 2/2...-----")
bouncing_bar()
print("-----Predicted if it's an Onshore Breeze!-----")
print()
time.sleep(0.05)
print()
time.sleep(0.05)
print()
time.sleep(0.05)
print()
time.sleep(0.05)
print()
time.sleep(0.05)
print()
time.sleep(0.05)
print()
time.sleep(0.05)

#Make a array of data for the csv file
record = {
    "timestamp": datetime.now().isoformat(timespec="seconds"),
    "Mainland Air Temp": data_main_air_temp,
    "Humidity (%)": data_humidity_per,
    "Direction Degree": direction_deg,
    "Direction label": direction_label,
    "Gusting": data_gusting,
    "Atmospheric Pressure (IN)": data_pressure,
    "Precipitation Rate": data_rainfall,
    "Bay Temp": data_bay_temp,
    "Salinity": data_salinity,
    "LBI Air Temp": data_lbi_temp,
    "Ocean Temp": data_ocean_temp,
    "Onshore flag": data_onshore_flag,
    "Pred Direction Degree": direction_deg,
    "Pred Direction label": direction_label,
    "Pred Wind Speed": speed_pred_lr,
    "Pred Wind Gust": gust_pred_lr,
    "Pred Onshore flag": onshore_pred_flag,
}

#Save the record to a csv file
pred_path = "results/prediction_results.csv"

if os.path.exists(pred_path):
    pred = pd.read_csv(pred_path)
    pred = pd.concat([pred, pd.DataFrame([record])], ignore_index=True)
else:
    pred = pd.DataFrame([record])

pred.to_csv(pred_path, index=False)
print(f"-----Saved results to {pred_path}-----")
bouncing_bar()
pred_path = "results/prediction_results.txt"
os.makedirs(os.path.dirname(pred_path), exist_ok=True)

# Build a one line string
line_parts = [f"{k}={v}" for k, v in record.items()]
line = "; ".join(line_parts)

# Append to the txt file
with open(pred_path, "a", encoding="utf-8") as f:
    f.write(line + "\n")
print(f"-----Saved results to {pred_path}-----")
bouncing_bar()
print()

#Print the MAE report to the terminal
print(f"-----Wind Speed: {speed_pred_lr}-----")
print(f"-----Wind Gust: {gust_pred_lr}-----")
print(f"-----Wind Direction Degrees: {direction_pred_deg}-----")
print(f"-----Wind Direction Label: {direction_pred_label}-----")
print(f"-----Onshore Breeze from Direction: {onshore_pred_flag}-----")
print()

# Beaufort Scaled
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

def beaufort_from_mph(speed):
    speed = max(speed, 0)
    match = None
    for name, info in beaufort.items():
        if speed >= info["mph"][0]:
            match = name
        else: break
    return match, beaufort[match]

match, beaufort = beaufort_from_mph(speed_pred_lr)

print(f"-----Wind Description: {match}-----")
print(f"-----Beafort Scale Force: {beaufort['Force']}-----")
print(f"-----Sea Description: {beaufort['Sea']}-----")
print(f"-----Land Description: {beaufort['Land']}")

print()
print("---------")
print("---------")
print("---------")
print()
print("-----Huh. That's it. If you would like to do some more predicting, you know where to go-----"    )
print()
print("-----You can find your predictions as a csv and a txt file in the results folder. When you run this program again, the results will be appended to the existing files-----")  
print("\n\n\n")
while True:
    reply = input("------Press Enter to close the program-----").strip().lower()
    if reply in (""):
        break
    print()
    print("-----Please press enter to close-----")
    print()
print()
print()
print()
