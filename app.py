import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from dash import Dash, dash_table, dcc, html, Input, Output
import plotly.graph_objects as go


# -----------------------------
# MODEL CLASSES — MATCHES best_model.pt
# -----------------------------
class NumericMLP(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, drop):
        super().__init__()
        layers, prev = [], in_dim

        for h in hidden:
            layers += [
                nn.Linear(prev, h),
                nn.LayerNorm(h),
                nn.GELU(),
                nn.Dropout(drop),
            ]
            prev = h

        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class CatEmbedder(nn.Module):
    def __init__(self, vocab_sizes, embed_dim, out_dim, drop):
        super().__init__()

        self.embs = nn.ModuleList([
            nn.Embedding(v + 1, embed_dim, padding_idx=0)
            for v in vocab_sizes
        ])

        self.proj = nn.Sequential(
            nn.Linear(embed_dim * len(vocab_sizes), out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(drop),
        )

    def forward(self, cats):
        e = torch.cat([emb(c) for emb, c in zip(self.embs, cats)], dim=-1)
        return self.proj(e)


class PolyInsiderNet(nn.Module):
    def __init__(self):
        super().__init__()

        fusion_dim = 64

        self.numeric_branch = NumericMLP(4, [32, 64, 32], fusion_dim, 0.3)
        self.cat_branch = CatEmbedder([2], 8, fusion_dim, 0.3)
        self.cls_token = nn.Parameter(torch.randn(1, 1, fusion_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=fusion_dim,
            nhead=2,
            dim_feedforward=fusion_dim * 4,
            dropout=0.3,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.fusion = nn.TransformerEncoder(
            encoder_layer,
            num_layers=1,
        )

        self.head = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(fusion_dim // 2, 1),
        )

    def forward(self, numeric, cats):
        n = self.numeric_branch(numeric)
        c = self.cat_branch(cats)

        B = n.size(0)
        cls = self.cls_token.expand(B, -1, -1)

        tokens = torch.stack([n, c], dim=1)
        x = torch.cat([cls, tokens], dim=1)
        x = self.fusion(x)

        return self.head(x[:, 0]).squeeze(-1)


# -----------------------------
# LOAD DATA
# -----------------------------
df = pd.read_csv("cleaned_polysights_data.csv", low_memory=False)

df["price"] = pd.to_numeric(df["price"], errors="coerce")
df["size"] = pd.to_numeric(df["size"], errors="coerce")

df = df.dropna(subset=["price", "size"]).copy()

df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

df["log_price"] = np.log1p(df["price"])
df["log_size"] = np.log1p(df["size"])

df = df.reset_index(drop=True)
df["row_id"] = df.index


# -----------------------------
# LOAD MODEL + CREATE LIKELIHOOD SCORES
# -----------------------------
model = PolyInsiderNet()
model.load_state_dict(torch.load("best_model.pt", map_location="cpu"))
model.eval()

features = ["price", "size", "log_price", "log_size"]

scaler = StandardScaler()
X = scaler.fit_transform(df[features]).astype(np.float32)

outcome_enc = np.zeros(len(df), dtype=np.int64)

with torch.no_grad():
    numeric_tensor = torch.tensor(X, dtype=torch.float32)
    outcome_tensor = torch.tensor(outcome_enc, dtype=torch.long)

    logits = model(numeric_tensor, [outcome_tensor])

    # Sigmoid converts raw logits into probabilities between 0 and 1
    probs = torch.sigmoid(logits).numpy()

df["risk_score"] = probs.round(4)


def risk_label(score):
    if score >= 0.90:
        return "HIGH"
    elif score >= 0.40:
        return "MEDIUM"
    return "LOW"


def make_reason(row):
    reasons = []

    if row["risk_score"] >= 0.70:
        reasons.append("high model confidence")

    if row["size"] > 1000:
        reasons.append("large trade size")

    if row["price"] < 0.20 or row["price"] > 0.80:
        reasons.append("extreme entry price")

    return " + ".join(reasons) if reasons else "normal activity"


df["risk_level"] = df["risk_score"].apply(risk_label)
df["reason"] = df.apply(make_reason, axis=1)


# -----------------------------
# DISPLAY DATAFRAME
# -----------------------------
display_df = df.copy()

display_df["Market Trade"] = display_df["market_title"]
display_df["Outcome"] = display_df["outcome"]
display_df["Trade Time"] = display_df["timestamp"].dt.strftime("%I:%M %p %B %d %Y")
display_df["Entry Price"] = display_df["price"].apply(lambda x: f"${x:.2f}")
display_df["Trade Size"] = display_df["size"].round(0).astype(int)
display_df["Likelihood Score"] = display_df["risk_score"]
display_df["Risk Level"] = display_df["risk_level"]
display_df["Reason"] = display_df["reason"]
display_df["Username"] = display_df["username"]
display_df["Wallet ID"] = display_df["wallet"]

table_df = display_df[
    [
        "row_id",
        "Market Trade",
        "Outcome",
        "Trade Time",
        "Entry Price",
        "Trade Size",
        "Likelihood Score",
        "Risk Level",
        "Reason",
        "Username",
        "Wallet ID",
    ]
].copy()


# -----------------------------
# DASH APP
# -----------------------------
app = Dash(__name__)

app.layout = html.Div(
    style={
        "backgroundColor": "#0e1117",
        "color": "white",
        "minHeight": "100vh",
        "padding": "35px",
        "fontFamily": "Arial",
    },
    children=[
        html.H1(
            "eXIT Insider Trade Scanner",
            style={
                "fontSize": "42px",
                "marginBottom": "5px",
            },
        ),

        html.P(
            "Search Polymarket-style trades and surface activity likely to be insider trading.",
            style={
                "color": "#b8b8b8",
                "marginBottom": "30px",
            },
        ),

        html.Div(
            style={
                "display": "grid",
                "gridTemplateColumns": "repeat(4, 1fr)",
                "gap": "20px",
                "marginBottom": "25px",
            },
            children=[
                html.Div([
                    html.P("Total Trades Loaded", style={"color": "#b8b8b8"}),
                    html.H2(f"{len(df):,}"),
                ]),
                html.Div([
                    html.P("High Risk Trades", style={"color": "#b8b8b8"}),
                    html.H2(f"{len(df[df['risk_level'] == 'HIGH']):,}"),
                ]),
                html.Div([
                    html.P("Average Likelihood Score", style={"color": "#b8b8b8"}),
                    html.H2(f"{df['risk_score'].mean():.4f}"),
                ]),
                html.Div([
                    html.P("Max Likelihood Score", style={"color": "#b8b8b8"}),
                    html.H2(f"{df['risk_score'].max():.4f}"),
                ]),
            ],
        ),

        html.H2("Flagged Trades"),

        dash_table.DataTable(
            id="trade-table",
            data=table_df.to_dict("records"),
            columns=[{"name": col, "id": col} for col in table_df.columns],
            hidden_columns=["row_id"],
            page_size=20,
            sort_action="native",
            filter_action="native",
            row_selectable="single",
            selected_rows=[],
            style_table={
                "overflowX": "auto",
                "height": "600px",
                "overflowY": "auto",
                "border": "1px solid #333",
            },
            style_header={
                "backgroundColor": "#1f2430",
                "color": "white",
                "fontWeight": "bold",
                "border": "1px solid #333",
            },
            style_cell={
                "backgroundColor": "#111827",
                "color": "white",
                "border": "1px solid #333",
                "fontSize": "13px",
                "padding": "8px",
                "textAlign": "left",
                "maxWidth": "300px",
                "overflow": "hidden",
                "textOverflow": "ellipsis",
            },
            style_data_conditional=[
                {
                    "if": {"filter_query": "{Risk Level} = HIGH"},
                    "backgroundColor": "#1a1111",
                    "color": "#ffdddd",
                },
                {
                    "if": {"state": "selected"},
                    "backgroundColor": "#403030",
                    "border": "1px solid #ff4d4d",
                },
            ],
        ),

        html.Div(
            id="selected-trade-info",
            style={
                "marginTop": "25px",
                "marginBottom": "10px",
                "fontSize": "16px",
                "color": "#dddddd",
            },
        ),

        html.H2("Price Action Graph"),

        dcc.Graph(
            id="price-graph",
            style={
                "height": "500px",
            },
        ),
    ],
)


# -----------------------------
# CALLBACK
# -----------------------------
@app.callback(
    Output("price-graph", "figure"),
    Output("selected-trade-info", "children"),
    Input("trade-table", "derived_virtual_data"),
    Input("trade-table", "derived_virtual_selected_rows"),
)
def update_graph(rows, selected_rows):
    if rows is None:
        rows = table_df.to_dict("records")

    if not selected_rows:
        fig = go.Figure()
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0e1117",
            plot_bgcolor="#0e1117",
            title="Click a row to view price action",
        )
        return fig, "Click a row in the table to view the market graph."

    selected_row = rows[selected_rows[0]]
    row_id = int(selected_row["row_id"])

    selected_trade = df.iloc[row_id]

    market = selected_trade["market_title"]
    trade_time = selected_trade["timestamp"]

    chart_df = df[df["market_title"].astype(str) == str(market)].copy()
    chart_df = chart_df.dropna(subset=["timestamp", "price"])
    chart_df = chart_df.sort_values("timestamp")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=chart_df["timestamp"],
            y=chart_df["price"],
            mode="lines",
            name="Market Price",
            line=dict(width=3),
        )
    )

    trade_time_py = trade_time.to_pydatetime()

    fig.add_shape(
        type="line",
        x0=trade_time_py,
        x1=trade_time_py,
        y0=0,
        y1=1,
        xref="x",
        yref="paper",
        line=dict(color="red", width=3),
    )

    fig.add_annotation(
        x=trade_time_py,
        y=1,
        xref="x",
        yref="paper",
        text="Selected Trade",
        showarrow=False,
        font=dict(color="red"),
        yanchor="bottom",
    )

    fig.add_trace(
        go.Scatter(
            x=[trade_time_py],
            y=[selected_trade["price"]],
            mode="markers",
            name="Selected Trade",
            marker=dict(size=12, color="red"),
            text=[
                f"Trade Time: {trade_time.strftime('%I:%M %p %B %d %Y')}<br>"
                f"Price: ${selected_trade['price']:.2f}<br>"
                f"Likelihood Score: {selected_trade['risk_score']:.4f}"
            ],
            hoverinfo="text",
        )
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        title=f"Price Action: {market}",
        xaxis_title="Time",
        yaxis_title="Market Price",
        hovermode="x unified",
    )

    info = (
        f"Selected Trade: {market} | "
        f"Outcome: {selected_trade.get('outcome', 'N/A')} | "
        f"Time: {trade_time.strftime('%I:%M %p %B %d %Y')} | "
        f"Likelihood Score: {selected_trade['risk_score']:.4f}"
    )

    return fig, info


# -----------------------------
# RUN
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)