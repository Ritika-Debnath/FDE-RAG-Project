# Main FastAPI application entry point — wires up config, routes, static files, and templates.

from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from app.api.routes import router
from app.core.config import get_settings, BASE_DIR
from app.core.logging import configure_logging
from app.services.audit import init_db


# --- App bootstrap: logging, settings, and database initialization ---
configure_logging()
settings = get_settings()
init_db()


# --- Create FastAPI app and attach API router ---
app = FastAPI(title= settings.app_name, version= "1.0.0")
app.include_router(router)


# --- Serve static assets (CSS/JS) and set up Jinja2 HTML templates ---
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name= "static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


# --- Home page route: renders the main chat UI ---
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request, "app_name": settings.app_name})