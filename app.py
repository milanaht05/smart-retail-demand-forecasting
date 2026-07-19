import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import plotly.utils
import json
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

model = joblib.load("model.pkl")
model_columns = joblib.load("model_columns.pkl")
df = pd.read_excel("retail_sales.xlsx")
df["Date"] = pd.to_datetime(df["Date"])
DAY_NAMES = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}
df["Day_Name"] = df["Day_of_Week"].map(DAY_NAMES)

CATEGORIES = sorted(df["Category"].unique().tolist())
CHART_COLORS = ["#4338CA", "#0E9F6E", "#D97706", "#E5484D", "#0EA5E9"]
CHART_TEMPLATE = "plotly_white"


def month_to_season(m):
    if m in [12, 1, 2]:
        return "Winter"
    elif m in [3, 4, 5]:
        return "Spring"
    elif m in [6, 7, 8]:
        return "Summer"
    else:
        return "Fall"


def predict_from_form(form):
    store_id = float(form["store_id"])
    product_id = float(form["product_id"])
    category = form["category"]
    price = float(form["price"])
    promotion = float(form["promotion"])
    holiday = float(form["holiday"])
    day_of_week = float(form["day_of_week"])
    month = float(form["month"])
    temperature = float(form["temperature"])
    advertising_spend = float(form["advertising_spend"])
    previous_week_sales = float(form["previous_week_sales"])

    row = pd.DataFrame([np.zeros(len(model_columns))], columns=model_columns)
    row["Store_ID"] = store_id
    row["Product_ID"] = product_id
    row["Price"] = price
    row["Promotion"] = promotion
    row["Holiday"] = holiday
    row["Day_of_Week"] = day_of_week
    row["Month"] = month
    row["Temperature"] = temperature
    row["Advertising_Spend"] = advertising_spend
    row["Previous_Week_Sales"] = previous_week_sales

    # Engineered features -- must match train_model.py exactly
    row["Is_Weekend"] = 1 if day_of_week >= 5 else 0
    season = month_to_season(int(month))
    season_col = f"Season_{season}"
    if season_col in row.columns:
        row[season_col] = 1

    cat_col = f"Category_{category}"
    if cat_col in row.columns:
        row[cat_col] = 1

    result = model.predict(row)[0]
    return result, category, price, advertising_spend, day_of_week


def build_charts(category, price, advertising_spend, day_of_week, predicted_demand):
    filtered = df[df["Category"] == category]
    charts = {}

    # Trend line
    daily = filtered.groupby("Date")["Units_Sold"].sum().reset_index()
    fig = px.line(daily, x="Date", y="Units_Sold", template=CHART_TEMPLATE,
                  color_discrete_sequence=["#4338CA"])
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=260)
    charts["trend"] = json.loads(json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder))

    # Store split pie
    store_total = filtered.groupby("Store_ID")["Units_Sold"].sum().reset_index()
    fig = px.pie(store_total, names="Store_ID", values="Units_Sold", hole=0.45,
                 template=CHART_TEMPLATE, color_discrete_sequence=CHART_COLORS)
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=260)
    charts["store_pie"] = json.loads(json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder))

    # Price vs demand scatter with live marker
    sample = filtered.sample(min(400, len(filtered)), random_state=1)
    fig = px.scatter(sample, x="Price", y="Units_Sold", opacity=0.35,
                      template=CHART_TEMPLATE, color_discrete_sequence=["#94A3B8"])
    fig.add_trace(go.Scatter(x=[price], y=[predicted_demand], mode="markers",
                              marker=dict(size=16, color="#E5484D", symbol="star",
                                          line=dict(width=2, color="white")),
                              name="Your input"))
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=280, showlegend=False)
    charts["price_scatter"] = json.loads(json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder))

    # Day of week bar, highlighted
    day_avg = filtered.groupby("Day_Name")["Units_Sold"].mean().reindex(
        ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]).reset_index()
    colors = ["#4338CA" if d == DAY_NAMES[int(day_of_week)] else "#C7CCFA" for d in day_avg["Day_Name"]]
    fig = go.Figure(go.Bar(x=day_avg["Day_Name"], y=day_avg["Units_Sold"], marker_color=colors))
    fig.update_layout(template=CHART_TEMPLATE, margin=dict(l=10, r=10, t=10, b=10), height=280)
    charts["day_bar"] = json.loads(json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder))

    # Advertising spend vs demand scatter with live marker
    sample2 = filtered.sample(min(500, len(filtered)), random_state=2)
    fig = px.scatter(sample2, x="Advertising_Spend", y="Units_Sold", opacity=0.35,
                      template=CHART_TEMPLATE, color_discrete_sequence=["#94A3B8"])
    fig.add_trace(go.Scatter(x=[advertising_spend], y=[predicted_demand], mode="markers",
                              marker=dict(size=16, color="#0E9F6E", symbol="star",
                                          line=dict(width=2, color="white")),
                              name="Your input"))
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=300, showlegend=False)
    charts["ad_scatter"] = json.loads(json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder))

    return charts


@app.route("/")
def home():
    return render_template("index.html", categories=CATEGORIES)


@app.route("/api/update", methods=["POST"])
def api_update():
    """Single endpoint: given current form inputs, return the live prediction
    AND the freshly filtered chart data, all in one JSON response."""
    form = request.json
    predicted_demand, category, price, advertising_spend, day_of_week = predict_from_form(form)
    charts = build_charts(category, price, advertising_spend, day_of_week, predicted_demand)

    return jsonify({
        "predicted_demand": round(float(predicted_demand)),
        "charts": charts
    })


if __name__ == "__main__":
    app.run(debug=True)
