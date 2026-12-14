from pathlib import Path
import json

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from typing import Literal

from .harness import ROOT, evaluate

app=FastAPI(title="Evaluation Explorer")


@app.get("/",response_class=HTMLResponse)
async def home():
    return Path(__file__).with_name("explorer.html").read_text()


@app.post("/run/{profile}")
async def run(profile: Literal["grounded","speculative"]):
    return await evaluate(profile)


@app.get("/reports/{name}")
async def report(name: Literal["baseline","regression"]):
    path=ROOT/"artifacts"/(name+".json")
    if not path.exists():
        raise HTTPException(404,"Report has not been generated locally")
    return json.loads(path.read_text())
