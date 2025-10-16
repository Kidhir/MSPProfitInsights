import pandas as pd

finance = pd.read_csv("finance_data.csv")
clients = pd.read_csv("client_data.csv")
ops = pd.read_csv("ops_data.csv")

def summarize_finance(finance):
    return finance.groupby("department")["spend"].sum()

def top_clients(clients, n=5):
    return clients.sort_values("revenue", ascending=False).head(n)