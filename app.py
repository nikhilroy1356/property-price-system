"""Flask web app: prediction API + dataset explorer."""
import json
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory
from train_model import FEATURES

app = Flask(__name__)
model = joblib.load("models/price_model.joblib")
metrics = json.load(open("models/metrics.json"))
DF = pd.read_csv("data/all_properties.csv")

META = {
    "localities": {c: sorted(g.locality.unique().tolist()) for c, g in DF.groupby("city")},
    "property_types": sorted(DF.property_type.unique().tolist()),
    "furnishing": ["Unfurnished", "Semi-Furnished", "Furnished"],
    "metrics": metrics,
}


def subset(city):
    return DF if city in (None, "", "All") else DF[DF.city == city]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/meta")
def meta():
    return jsonify(META)


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        d = request.get_json(force=True)
        row = {k: d[k] for k in FEATURES}
        for k in ["area_sqft", "bedrooms", "bathrooms", "age_years", "floor", "parking", "lift"]:
            row[k] = int(row[k])
        row["distance_km"] = float(row["distance_km"])
        price = float(model.predict(pd.DataFrame([row]))[0])
        mae = metrics["results"][metrics["best_model"]]["mae_lakh"]
        return jsonify({"price_lakh": round(price, 2),
                        "low": round(max(price - 1.5 * mae, 1), 2),
                        "high": round(price + 1.5 * mae, 2),
                        "per_sqft": round(price * 100000 / row["area_sqft"])})
    except (KeyError, ValueError, TypeError) as e:
        return jsonify({"error": f"Please check your inputs ({e})"}), 400


@app.route("/api/dataset")
def dataset():
    d = subset(request.args.get("city"))
    q = request.args.get("q", "").strip().lower()
    if q:
        d = d[d.locality.str.lower().str.contains(q)]
    sort = request.args.get("sort", "price_lakh")
    if sort in d.columns:
        d = d.sort_values(sort, ascending=request.args.get("dir") == "asc")
    page, size = int(request.args.get("page", 1)), 12
    return jsonify({"total": len(d), "page": page, "size": size,
                    "rows": d.iloc[(page - 1) * size: page * size].to_dict("records")})


@app.route("/api/stats")
def stats():
    d = subset(request.args.get("city"))
    return jsonify({
        "count": len(d),
        "avg_price": round(d.price_lakh.mean(), 1),
        "avg_ppsf": round(d.price_per_sqft.mean()),
        "avg_area": round(d.area_sqft.mean()),
        "by_bedrooms": d.groupby("bedrooms").price_lakh.mean().round(1).to_dict(),
        "by_locality": d.groupby("locality").price_per_sqft.mean().round().sort_values().to_dict(),
        "scatter": d.sample(min(250, len(d)), random_state=1)[["area_sqft", "price_lakh"]].to_dict("records"),
    })


@app.route("/download/<path:name>")
def download(name):
    return send_from_directory("data", name, as_attachment=True)


if __name__ == "__main__":
    app.run(debug=True)
