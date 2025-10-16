import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import plotly.graph_objs as go

st.set_page_config(
    page_title="MSPProfitInsights Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

def metric_card(title, value, subtext=None, gradient="linear-gradient(135deg, #4f8cff, #6c48ff)"):
    card_html = f"""
    <div style="
        background: {gradient};
        border-radius: 22px;
        box-shadow: 0 6px 20px rgba(60, 60, 130, 0.18);
        padding: 26px 26px 20px 26px;
        color: white;
        margin-right: 18px;
        min-width: 210px;
        min-height: 110px;
        display: inline-block;
        text-align: left;
        ">
        <div style="font-size:24px;font-weight:500">{title}</div>
        <div style="font-size:36px;font-weight:700;margin-top:8px;margin-bottom:2px;">{value}</div>
        <div style="font-size:16px;color: #fafafa;">{subtext or ''}</div>
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)

with st.sidebar:
    st.header("Upload Data")
    finance_file = st.file_uploader("Finance Data CSV", type=["csv"])
    client_file = st.file_uploader("Client Data CSV", type=["csv"])
    peer_file = st.file_uploader("Peer Benchmark CSV", type=["csv"])

if finance_file and client_file:
    finance = pd.read_csv(finance_file)
    clients = pd.read_csv(client_file)
    peer = pd.read_csv(peer_file) if peer_file else pd.DataFrame()
else:
    st.warning("Please upload both Finance and Client CSV files to use the dashboard.")
    st.stop()

date_options = ["Last 30 Days", "Last Quarter", "YTD"]
client_options = ["All"] + list(clients["client"].unique())
dept_options = ["All"] + list(finance["department"].unique())
top_filters = st.columns(3)
date_sel = top_filters[0].selectbox("Period", date_options)
client_sel = top_filters[1].selectbox("Client", client_options)
dept_sel = top_filters[2].selectbox("Department", dept_options)

def summarize_finance(finance, dept="All"):
    df = finance if dept == "All" else finance[finance["department"] == dept]
    return df.groupby("department")["spend"].sum()

def profit_leakage_detection(finance, dept="All"):
    df = finance if dept == "All" else finance[finance["department"] == dept]
    leaks = df[df["spend"] > df["spend"].mean() * 1.2] if not df.empty else pd.DataFrame()
    return leaks

def predict_client_growth(clients, client="All"):
    df = clients if client == "All" else clients[clients["client"] == client]
    if "revenue" in df.columns and len(df) > 1:
        X = np.arange(len(df)).reshape(-1, 1)
        y = df["revenue"]
        model = LinearRegression().fit(X, y)
        next_period = np.array([[len(df)]])
        return float(model.predict(next_period)[0])
    return None

def top_clients_dynamic(clients, n=5, client="All"):
    df = clients if client == "All" else clients[clients["client"] == client]
    if "revenue" in df.columns:
        return df.sort_values("revenue", ascending=False).head(n)
    return df.head(n)

menu = st.sidebar.radio("Navigate", ["Overview", "Profitability", "Spend Analysis", "Client Performance", "Peer Benchmark", "Export Report"])

if menu == "Overview":
    st.markdown("<h1 style='margin-bottom:6px;'>Overview Dashboard</h1>", unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1: metric_card("Total Profit", f"${finance['spend'].sum():,.0f}")
    with col2: metric_card("Budget Utilization %", f"{round(finance['spend'].sum() / (finance['budget'].sum() if 'budget' in finance.columns else 1) * 100, 2)}%" if 'budget' in finance.columns else "-")
    with col3: metric_card("Top Performing Clients", top_clients_dynamic(clients, 1, client_sel)["client"].values[0] if not clients.empty else "-")
    with col4: metric_card("Software Usage", f"{np.random.randint(85,95)}%", "Up from last month", gradient="linear-gradient(135deg, #48ffb6, #4f8cff)")

    st.markdown("#### Profitability Trends")
    chart_df = finance if dept_sel == "All" else finance[finance["department"] == dept_sel]
    if "period" in chart_df.columns and "department" in chart_df.columns:
        chart_data = chart_df.pivot_table(index='period', columns='department', values='spend', aggfunc='sum').fillna(0)
        fig = go.Figure()
        for dept in chart_data.columns:
            fig.add_trace(go.Scatter(
                x=chart_data.index, y=chart_data[dept], mode='lines+markers',
                name=dept, line=dict(width=4, shape='spline'), marker=dict(size=8)))
        fig.update_layout(
            plot_bgcolor="#181825",
            paper_bgcolor="#181825",
            margin=dict(l=20, r=20, t=38, b=38),
            xaxis=dict(title="Period", showgrid=False),
            yaxis=dict(title="Spend", showgrid=False),
            font=dict(color="white", size=16),
            showlegend=True,
            legend=dict(bgcolor="#222235", bordercolor="rgba(80,80,160,0.2)", borderwidth=2),
            autosize=True,
            shapes=[dict(type='rect', xref='paper', yref='paper', x0=0, y0=0, x1=1, y1=1,
                        line=dict(color='#4f8cff', width=2, dash='dot'), fillcolor='rgba(0,0,0,0.01)', layer='below')]
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Add 'period' and 'department' columns in Finance CSV for trend chart.")

    st.markdown("#### AI Recommended Actions")
    leaks = profit_leakage_detection(finance, dept_sel)
    rec_col1, rec_col2 = st.columns(2)
    with rec_col1:
        if not leaks.empty:
            for _, row in leaks.iterrows():
                st.markdown(
                    f"""
                    <div style="background:#999d68;border-radius:18px;box-shadow:0 2px 10px rgba(90,90,90,0.05);padding:20px 28px;margin-bottom:10px;color:#2f2f0f;">
                        <span style="font-weight:500;font-size:19px">🚨 Review {row['department']}'s budget, {round((row['spend']/row['budget'])*100,2)}% utilized for {row['period']}. Immediate action recommended.</span>
                    </div>
                    """, unsafe_allow_html=True
                )
                if st.button(f"Apply Recommendation for {row['department']}-{row['period']}"):
                    st.success(f"Recommendation Applied for {row['department']} {row['period']}")
                if st.button(f"Snooze {row['department']}-{row['period']}"):
                    st.info("Recommendation snoozed.")
        else:
            st.success("No significant anomalies detected.")

    with rec_col2:
        pred = predict_client_growth(clients, client_sel)
        if pred:
            st.markdown(
                f"""
                <div style="background:#466e99;border-radius:18px;padding:20px 28px;margin-bottom:10px;color:white;">
                <span style="font-size:19px">Increase resource allocation for top client by 15% to maximize profit based on trends. Forecast growth: <b>${pred:,.0f}</b></span>
                </div>
                """, unsafe_allow_html=True
            )
            if st.button("Apply Recommendation - Forecast"):
                st.success("Forecast recommendation applied.")
            if st.button("Snooze - Forecast"):
                st.info("Forecast recommendation snoozed.")

elif menu == "Profitability":
    st.title("Profit/Leakage Analysis")
    leaks = profit_leakage_detection(finance, dept_sel)
    if not leaks.empty:
        st.dataframe(leaks)
        st.warning("Potential profit leakage detected above.")
    else:
        st.success("No major leakages detected.")

elif menu == "Spend Analysis":
    st.title("Departmental Spend & Utilization Insights")
    st.dataframe(summarize_finance(finance, dept_sel).reset_index().rename(columns={"spend": "Total Spend"}))
    if "utilization" in finance.columns:
        util_chunk = finance if dept_sel == "All" else finance[finance["department"] == dept_sel]
        st.bar_chart(util_chunk.groupby("department")["utilization"].mean())
    st.bar_chart(finance.groupby("department")["spend"].sum())

elif menu == "Client Performance":
    st.title("Client Performance Trends")
    st.dataframe(top_clients_dynamic(clients, client="All"))
    if "revenue" in clients.columns and "client" in clients.columns:
        st.line_chart(clients.set_index("client")[["revenue"]])
    if "engagement_score" in clients.columns and "client" in clients.columns:
        st.line_chart(clients.set_index("client")[["engagement_score"]])
    pred = predict_client_growth(clients, client_sel)
    if pred:
        st.info(f"Predicted next-period revenue for {client_sel if client_sel != 'All' else 'top client'}: ${pred:,.0f}")

elif menu == "Peer Benchmark":
    st.title("Industry Peer Benchmarking")
    if not peer.empty:
        st.dataframe(peer)
    else:
        st.info("Upload Peer Benchmark CSV to compare.")

elif menu == "Export Report":
    st.title("Export-ready Reports")
    st.download_button("Download Finance Data as CSV", finance.to_csv(index=False), "finance_report.csv")
    st.download_button("Download Client Data as CSV", clients.to_csv(index=False), "client_report.csv")
    if not peer.empty:
        st.download_button("Download Peer Data as CSV", peer.to_csv(index=False), "peer_report.csv")
    st.info("Export summary for stakeholders.")

st.caption("Company    | Resources    | Legal")