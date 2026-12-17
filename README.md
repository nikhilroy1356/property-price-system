# Ghar Value – Property Price Prediction System

## Run it
```
pip install -r requirements.txt
python generate_data.py     # creates CSV datasets in /data
python train_model.py       # trains models, saves models/price_model.joblib
python app.py               # open http://127.0.0.1:5000
```
Use your own data: save it as data/all_properties.csv with the same columns, then run train_model.py again.
