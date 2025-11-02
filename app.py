from dash import Dash, html, dcc, dash_table
import dash_bootstrap_components as dbc
import dash  # <— import dash itself
from flask import Flask
from pathlib import Path

import Utilities.py_tools as Manager

# Initialize app with pages enabled
app = Dash(
    __name__,
    use_pages=True,  # 👈 REQUIRED for dash.page_container to work
    external_stylesheets=[dbc.themes.BOOTSTRAP],
    suppress_callback_exceptions=True
)
server = app.server

# Optional: Navbar
navbar = dbc.NavbarSimple(
    children=[
        dbc.NavItem(dbc.NavLink("Home", href="/")),
        dbc.NavItem(dbc.NavLink("Basic Analysis", href="/basic-analysis")),
    ],
    brand="ML Workbench - Dash",
    color="dark",
    dark=True,
)

# Layout
app.layout = dbc.Container([
    navbar,
    html.Hr(),
    dash.page_container  # 👈 this now works correctly
], fluid=True)

if __name__ == "__main__":
    app.run(debug=True, port=8050)
