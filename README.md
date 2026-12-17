# Ghar Value – Property Price Prediction System

## Run it
```
pip install -r requirements.txt
python generate_data.py     # creates CSV datasets in /data
python train_model.py       # trains models, saves models/price_model.joblib
python app.py               # open http://127.0.0.1:5000
```
Use your own data: save it as data/all_properties.csv with the same columns, then run train_model.py again.
## Deploy Project Online (Render)

This project can be deployed online using Render.

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Generate Dataset

```bash
python generate_data.py
```

### Step 3: Train Machine Learning Model

```bash
python train_model.py
```

### Step 4: Run Locally

```bash
python app.py
```

Open your browser and visit:

http://127.0.0.1:5000

### Step 5: Deploy on Render

1. Push your project to GitHub.
2. Open https://render.com/
3. Sign in using GitHub.
4. Click New + and select Web Service.
5. Connect your `property-price-system` repository.
6. Select the following settings:

**Environment:** Python 3

**Build Command:**
```bash
pip install -r requirements.txt && python generate_data.py && python train_model.py
```

**Start Command:**
```bash
gunicorn app:app
```

7. Click Deploy Web Service.
8. Once deployment succeeds, Render will provide a public website URL.

You can share this URL to demonstrate your Property Price Prediction System.
