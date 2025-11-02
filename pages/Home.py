import io
import json
from pathlib import Path
import base64
import pandas as pd
from flask import send_from_directory
from dash import html, dcc, dash_table, Input, Output, State, register_page
import dash_bootstrap_components as dbc
import Utilities.py_tools as Manager

# register this as the home page
register_page(__name__, path="/", name="Home")

BASE_DIR = Path(__file__).resolve().parent.parent
EXPORT_DIR = BASE_DIR / "exports"
EXPORT_DIR.mkdir(exist_ok=True)

def parse_contents(contents, filename):
    if not contents:
        return None
    content_type, content_string = contents.split(",", 1)
    decoded = base64.b64decode(content_string)
    try:
        if filename.lower().endswith(".csv"):
            df = pd.read_csv(io.BytesIO(decoded))
        else:
            df = pd.read_excel(io.BytesIO(decoded))
        return df
    except Exception as e:
        return str(e)

layout = dbc.Container([
    html.H3("Data Import (Dash prototype)"),
    html.Hr(),

    dbc.Row([
        dbc.Col([
            html.H5("Upload Files"),
            dcc.Upload(
                id="upload-data",
                children=html.Div(["Drag and Drop or ", html.A("Select Files")]),
                multiple=True,
                style={"border": "1px dashed #ccc", "padding": "10px"},
            ),
            html.Div(id="upload-status")
        ], width=4),

        dbc.Col([
            html.H5("API Fetcher"),
            dcc.Input(id="api-endpoint", placeholder="https://api.example.com/data", style={"width": "100%"}),
            dcc.Dropdown(
                id="api-method",
                options=[{"label": m, "value": m} for m in ["GET", "POST", "PUT", "DELETE"]],
                value="GET", clearable=False, style={"marginTop": "6px"}
            ),
            dcc.Textarea(id="api-headers", placeholder='Custom Headers (JSON)', style={"width": "100%", "height": "80px", "marginTop": "6px"}),
            dcc.Textarea(id="api-params", placeholder='Query Params (JSON)', style={"width": "100%", "height": "80px", "marginTop": "6px"}),
            html.Button("Fetch Data", id="fetch-api", n_clicks=0, className="btn btn-primary", style={"marginTop": "6px"}),
            html.Div(id="api-status", style={"marginTop": "8px"})
        ], width=8),
    ], className="g-3"),

    html.Hr(),
    html.Div(id="data-preview-area"),

    # Hidden store for data
    dcc.Store(id="stored-data", storage_type="session"),

    html.Div(id="export-area", style={"marginTop": "12px"}),
], fluid=True)

# ------------------ CALLBACKS ------------------

from dash import callback  # required for multipage callbacks

@callback(
    Output("upload-status", "children"),
    Output("stored-data", "data"),
    # Output("url", "href", allow_duplicate=True),
    Input("upload-data", "contents"),
    State("upload-data", "filename"),
    prevent_initial_call=True,
)
def handle_upload(contents_list, filenames):
    if not contents_list:
        return "", None
    combined = []
    for contents, filename in zip(contents_list, filenames):
        parsed = parse_contents(contents, filename)
        if isinstance(parsed, pd.DataFrame):
            try:
                df, metadata = Manager.validate_and_clean_data(parsed)
            except Exception:
                df, metadata = parsed, {}
            try:
                Manager.create_parquet(df=df, file_name=filename)
            except Exception:
                pass
            combined.append({"filename": filename, "rows": len(df), "columns": list(df.columns)})
        else:
            combined.append({"filename": filename, "error": str(parsed)})
    return html.Ul([html.Li(json.dumps(c)) for c in combined]), None


@callback(
    Output("api-status", "children"),
    Output("stored-data", "data", allow_duplicate=True),
    Input("fetch-api", "n_clicks"),
    State("api-endpoint", "value"),
    State("api-method", "value"),
    State("api-headers", "value"),
    State("api-params", "value"),
    prevent_initial_call=True,
)
def fetch_api(n_clicks, endpoint, method, headers_text, params_text):
    if not endpoint:
        return html.Div("Please provide an API endpoint", className="text-danger"), None

    try:
        headers = Manager.json_loads(headers_text) if headers_text else {}
        params = Manager.json_loads(params_text) if params_text else {}
    except Exception as e:
        return html.Div(f"Invalid JSON: {e}", className="text-danger"), None

    try:
        raw = Manager.fetch_api_data(endpoint=endpoint, method=method, headers=headers, params=params)
        if not raw:
            return html.Div("No data received from API", className="text-warning"), None

        df = pd.json_normalize(raw) if isinstance(raw, dict) else pd.DataFrame(raw)
        if df.empty:
            return html.Div("Received empty dataset", className="text-warning"), None

        data_records = df.head(500).to_dict(orient="records")
        preview = dash_table.DataTable(columns=[{"name": c, "id": c} for c in df.columns], data=df.head(50).to_dict(orient="records"), page_size=10)
        return html.Div([html.Div(f"Fetched {len(df)} records."), preview]), {"preview": data_records}

    except Exception as e:
        return html.Div(f"Fetch failed: {e}", className="text-danger"), None


@callback(
    Output("data-preview-area", "children"),
    Input("stored-data", "data"),
)
def show_preview(stored):
    if not stored:
        return html.Div("No data loaded yet.")
    data = stored.get("preview") if isinstance(stored, dict) else None
    if not data:
        return html.Div("No preview available.")
    columns = [{"name": k, "id": k} for k in data[0].keys()]
    table = dash_table.DataTable(columns=columns, data=data, page_size=10, style_table={"overflowX": "auto"})
    return table


@callback(
    Output("export-area", "children"),
    Input("stored-data", "data"),
)
def export_controls(stored):
    if not stored:
        return ""
    return html.Div([
        dcc.Input(id="export-name", placeholder="file_name", style={"marginRight": "8px"}),
        dcc.Dropdown(id="export-format", options=[{"label": f, "value": f} for f in ["CSV", "Parquet", "JSON"]], value="CSV", clearable=False, style={"width": "150px", "display": "inline-block", "marginRight": "8px"}),
        html.Button("Export", id="export-btn", n_clicks=0, className="btn btn-secondary"),
        html.Div(id="export-result", style={"marginTop": "8px"})
    ])


@callback(
    Output("export-result", "children"),
    Input("export-btn", "n_clicks"),
    State("export-name", "value"),
    State("export-format", "value"),
    State("stored-data", "data"),
    prevent_initial_call=True,
)
def do_export(n_clicks, name, fmt, stored):
    if not stored or "preview" not in stored:
        return html.Div("No data to export", className="text-danger")
    if not name:
        return html.Div("Provide a file name", className="text-warning")

    df = pd.DataFrame(stored["preview"])
    fname = f"{name}.{fmt.lower()}"
    out_path = EXPORT_DIR / fname
    try:
        if fmt == "CSV":
            df.to_csv(out_path, index=False)
        elif fmt == "Parquet":
            df.to_parquet(out_path)
        else:
            df.to_json(out_path, orient="records")
        url = f"/exports/{fname}"
        return html.A(f"Download {fname}", href=url)
    except Exception as e:
        return html.Div(f"Export failed: {e}", className="text-danger")
