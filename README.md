# Hyderabad PM2.5 Forecast (24 hours ahead)

## Run
    pip install -r requirements.txt
    python train.py
    uvicorn app:app --reload
Open http://127.0.0.1:8000/docs

Docker: `docker build -t aqi .` then `docker run -p 8000:8000 aqi`

## Method
Gradient boosting on past PM2.5, current weather and time features.
Time-based train/test split, compared with a "same as now" baseline (MAE).

## Data and limitations
PM2.5: Zoo Park, Hyderabad (TSPCB) station via OpenAQ, from Feb 2025.
Weather: Open-Meteo. One station only, with gaps in the readings.

## Results
Test MAE 9.93 vs 10.61 for a "same as now" baseline (about 6% lower).
