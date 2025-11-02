import dash
from dash import html, dcc, dash_table, Input, Output
import dash_bootstrap_components as dbc
import pandas as pd
import Utilities.py_tools as Manager

dash.register_page(
    __name__,
    path="/basic-analysis",
    name="Basic Analysis"
)


def layout_basic_analysis():
    # ✅ Fetch files every time the page is loaded
    file_name = Manager.files_details()

    if len(file_name) < 1:
        return dbc.Alert("Please import CSVs before using Basic Analysis", color="danger")

    return dbc.Container([
        html.H3("Basic Analysis", className="mt-3"),
        html.Hr(),

        dcc.Dropdown(
            id="selected-file",
            options=[{"label": f, "value": f} for f in file_name],
            placeholder="Select a dataset to analyze",
            style={"marginBottom": "15px"}
        ),

        dcc.RadioItems(
            id="analysis-option",
            options=[{"label": x, "value": x} for x in [
                "Data Insights", "Data Statistics", "Null Operations",
                "Duplicate Values", "Files Details"
            ]],
            value="Data Insights",
            inline=True,
        ),

        html.Div(id="analysis-content", style={"marginTop": "20px"})
    ], fluid=True)


@dash.callback(
    Output("analysis-content", "children"),
    Input("analysis-option", "value"),
    Input("selected-file", "value"),
)
def update_analysis(option, selected_file):
    if not selected_file:
        return dbc.Alert("Please select a file first.", color="warning")

    df = Manager.read_file(selected_file)

    if option == "Data Insights":
        return html.Div([
            html.H5("Data Overview"),
            html.P(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}"),
            html.P(f"Columns: {', '.join(df.columns)}"),
            html.P(f"Data Types:"),
            dash_table.DataTable(
                columns=[{"name": "Column", "id": "Column"}, {"name": "Dtype", "id": "Dtype"}],
                data=[{"Column": c, "Dtype": str(df[c].dtype)} for c in df.columns],
                page_size=10
            )
        ])

    elif option == "Data Statistics":
        desc = df.describe(include="all").reset_index()
        return dash_table.DataTable(
            columns=[{"name": i, "id": i} for i in desc.columns],
            data=desc.to_dict("records"),
            style_table={"overflowX": "auto"}
        )

    elif option == "Null Operations":
        nulls = df.isnull().sum().reset_index()
        nulls.columns = ["Column", "Null Count"]
        return dash_table.DataTable(
            columns=[{"name": i, "id": i} for i in nulls.columns],
            data=nulls.to_dict("records")
        )

    elif option == "Duplicate Values":
        dup_count = df.duplicated().sum()
        return html.Div(f"Duplicate rows found: {dup_count}")

    elif option == "Files Details":
        details = Manager.files_details()
        return html.Pre(str(details))

    else:
        return html.Div("Option not implemented yet.")


# 👇 Required for Dash to recognize the layout
layout = layout_basic_analysis
