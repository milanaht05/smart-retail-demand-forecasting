import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Smart Retail Demand Forecasting", page_icon="📊", layout="wide")

model = joblib.load("model.pkl")
model_columns = joblib.load("model_columns.pkl")
df = pd.read_excel("retail_sales.xlsx")
df["Date"] = pd.to_datetime(df["Date"])
day_names = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}
df["Day_Name"] = df["Day_of_Week"].map(day_names)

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

# ---- Theme / styling ----------------------------------------------------
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Sora:wght@600;700&family=Inter:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet">

<style>
  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
  .eyebrow {
      font-family: 'IBM Plex Mono', monospace;
      font-size: 11px;
      letter-spacing: 0.14em;
      text-transform: uppercase;
      color: #4338CA;
      font-weight: 500;
      display: flex;
      align-items: center;
      gap: 8px;
      margin-bottom: 4px;
  }
  .eyebrow::before {
      content: "";
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: #4338CA;
      display: inline-block;
      animation: pulse 1.6s ease-in-out infinite;
  }
  @keyframes pulse {
      0%, 100% { opacity: 1; }
      50% { opacity: 0.25; }
  }
  .page-title {
      font-family: 'Sora', sans-serif;
      font-size: 30px;
      font-weight: 700;
      margin: 4px 0 6px;
      letter-spacing: -0.01em;
      color: #12172B;
  }
  .page-sub {
      color: #6B7280;
      font-size: 14.5px;
      line-height: 1.5;
      margin-bottom: 10px;
  }
  .result-box {
      margin-top: 10px;
      padding: 18px;
      border-radius: 12px;
      background: linear-gradient(135deg, #4338CA 0%, #372FB0 100%);
      text-align: center;
      box-shadow: 0 10px 24px rgba(67, 56, 202, 0.25);
  }
  .result-label {
      font-family: 'IBM Plex Mono', monospace;
      font-size: 11px;
      color: #C7CCFA;
      letter-spacing: 0.08em;
      text-transform: uppercase;
  }
  .result-value {
      font-family: 'Sora', sans-serif;
      font-size: 32px;
      font-weight: 700;
      color: white;
      margin-top: 4px;
  }
  .live-tag {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      font-family: 'IBM Plex Mono', monospace;
      font-size: 10.5px;
      color: #0E9F6E;
      letter-spacing: 0.06em;
      margin-top: 6px;
  }
  .live-tag::before {
      content: "";
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: #0E9F6E;
      animation: pulse 1.6s ease-in-out infinite;
  }
  section[data-testid="stSidebar"] { background: #FFFFFF; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="eyebrow">Retail Analytics · Live</div>', unsafe_allow_html=True)
st.markdown('<div class="page-title">Smart Retail Demand Forecasting</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="page-sub">Charts and predictions update live as you change any input '
    '— no button needed.</div>',
    unsafe_allow_html=True,
)

# ---- Sidebar: LIVE inputs (every widget change reruns the whole app) ---
with st.sidebar:
    st.markdown("### Forecast Inputs")
    st.caption("Change anything below — everything updates instantly")

    store_id = st.number_input("Store ID", min_value=1, max_value=10, value=3, step=1)
    product_id = st.number_input("Product ID", min_value=1, max_value=20, value=12, step=1)
    category = st.selectbox("Category", CATEGORIES)
    price = st.slider("Price (₹)", 50, 500, 250)
    advertising_spend = st.slider("Advertising Spend (₹)", 0, 5000, 1500)
    promotion = st.selectbox("Promotion", ["No", "Yes"])
    holiday = st.selectbox("Holiday", ["No", "Yes"])
    day_of_week = st.select_slider("Day of Week", options=list(range(7)),
                                    value=5, format_func=lambda d: day_names[d])
    month = st.slider("Month", 1, 12, 11)
    temperature = st.slider("Temperature (°C)", 10.0, 42.0, 27.5)
    previous_week_sales = st.slider("Previous Week Sales", 0, 400, 210)

    # ---- Live prediction (recomputed on every rerun, i.e. every change) ---
    row = pd.DataFrame([np.zeros(len(model_columns))], columns=model_columns)
    row["Store_ID"] = store_id
    row["Product_ID"] = product_id
    row["Price"] = price
    row["Promotion"] = 1 if promotion == "Yes" else 0
    row["Holiday"] = 1 if holiday == "Yes" else 0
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

    predicted_demand = model.predict(row)[0]

    st.markdown(f"""
    <div class="result-box">
      <div class="result-label">Predicted Demand</div>
      <div class="result-value">{round(predicted_demand)} units</div>
    </div>
    <div class="live-tag">LIVE · UPDATES INSTANTLY</div>
    """, unsafe_allow_html=True)

# ---- Dashboard: charts filtered to the selected Category, LIVE ---------
filtered_df = df[df["Category"] == category]

st.markdown(f"#### Live view — filtered to **{category}**")

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("**Demand Trend Over Time**")
    daily = filtered_df.groupby("Date")["Units_Sold"].sum().reset_index()
    fig = px.line(daily, x="Date", y="Units_Sold", template=CHART_TEMPLATE,
                  color_discrete_sequence=["#4338CA"])
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=260)
    st.plotly_chart(fig, use_container_width=True, key="trend_chart")

with col2:
    st.markdown("**Store Split**")
    store_total = filtered_df.groupby("Store_ID")["Units_Sold"].sum().reset_index()
    fig = px.pie(store_total, names="Store_ID", values="Units_Sold", hole=0.45,
                 template=CHART_TEMPLATE, color_discrete_sequence=CHART_COLORS)
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=260)
    st.plotly_chart(fig, use_container_width=True, key="store_pie")

col3, col4 = st.columns(2)

with col3:
    st.markdown("**Price vs Demand — your input marked live**")
    sample = filtered_df.sample(min(400, len(filtered_df)), random_state=1)
    fig = px.scatter(sample, x="Price", y="Units_Sold", opacity=0.35,
                      template=CHART_TEMPLATE, color_discrete_sequence=["#94A3B8"])
    # Live marker showing the current form's price + predicted demand
    fig.add_trace(go.Scatter(
        x=[price], y=[predicted_demand], mode="markers",
        marker=dict(size=16, color="#E5484D", symbol="star",
                    line=dict(width=2, color="white")),
        name="Your input"
    ))
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=280, showlegend=False)
    st.plotly_chart(fig, use_container_width=True, key="price_scatter")

with col4:
    st.markdown("**Demand by Day of Week — your day highlighted**")
    day_avg = filtered_df.groupby("Day_Name")["Units_Sold"].mean().reindex(
        ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]).reset_index()
    colors = ["#4338CA" if d == day_names[day_of_week] else "#C7CCFA" for d in day_avg["Day_Name"]]
    fig = go.Figure(go.Bar(x=day_avg["Day_Name"], y=day_avg["Units_Sold"], marker_color=colors))
    fig.update_layout(template=CHART_TEMPLATE, margin=dict(l=10, r=10, t=10, b=10), height=280)
    st.plotly_chart(fig, use_container_width=True, key="day_bar")

st.markdown("**Advertising Spend vs Demand — your input marked live**")
sample2 = filtered_df.sample(min(500, len(filtered_df)), random_state=2)
fig = px.scatter(sample2, x="Advertising_Spend", y="Units_Sold", opacity=0.35,
                  template=CHART_TEMPLATE, color_discrete_sequence=["#94A3B8"])
fig.add_trace(go.Scatter(
    x=[advertising_spend], y=[predicted_demand], mode="markers",
    marker=dict(size=16, color="#0E9F6E", symbol="star", line=dict(width=2, color="white")),
    name="Your input"
))
fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=300, showlegend=False)
st.plotly_chart(fig, use_container_width=True, key="ad_scatter")
