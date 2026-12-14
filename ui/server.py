#!/usr/bin/env python3
"""Lokalni server za graficki interfejs alata hashjoin.

Server prima zahtjeve iz React aplikacije (ui/web), poziva C++ program
build/hashjoin sa opcijom --json i vraca rezultat. Sve radi lokalno.

Pokretanje (iz korijena projekta):
    pip3 install fastapi uvicorn python-multipart
    cmake --build build                  # napravi build/hashjoin
    (cd ui/web && npm install && npm run build)   # jednom, napravi ui/web/dist
    python3 ui/server.py
Zatim otvoriti http://localhost:8000
"""

import csv
import json
import re
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from typing import List, Optional, Tuple

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / "hashjoin"
DEMO = ROOT / "demo"
GEN = ROOT / "tools" / "generate_demo_data.py"
WORK = ROOT / "ui" / "radni"          # uploadovani fajlovi i rezultati (moze se obrisati)
DIST = ROOT / "ui" / "web" / "dist"   # izgradjena React aplikacija

DEMO_SETS = [
    {"id": "demo-kupci", "naziv": "Kupci i narudžbe",
     "opis": "Ravnomjerni ključevi; oko 5 % narudžbi pokazuje na kupca kojeg nema.",
     "lijeva": "kupci.csv", "desna": "narudzbe.csv", "kljuc": "kupac_id"},
    {"id": "demo-logovi", "naziv": "Korisnici i logovi",
     "opis": "Zipf samo u logovima: nekoliko korisnika pravi većinu zahtjeva, ali svaki log ima jednog korisnika (oko 2 miliona parova, 1 par po redu).",
     "lijeva": "korisnici.csv", "desna": "logovi.csv", "kljuc": "korisnik_id"},
    {"id": "demo-ponude", "naziv": "Ponude i stavke narudžbi",
     "opis": "Zipf sa obje strane: popularan proizvod ima mnogo ponuda i mnogo stavki, pa jedan red daje stotine parova (oko 10 miliona parova).",
     "lijeva": "ponude.csv", "desna": "stavke.csv", "kljuc": "proizvod_id"},
    {"id": "demo-odjeli", "naziv": "Odjeli i zaposlenici",
     "opis": "Mali primjer sa tekstualnim ključem (šifra odjela).",
     "lijeva": "odjeli.csv", "desna": "zaposlenici.csv", "kljuc": "sifra_odjela"},
]

PREVIEW_ROWS = 50
TOKEN_RE = re.compile(r"^[0-9a-f]{32}$")

app = FastAPI(title="hashjoin UI")


def read_header(path: Path) -> List[str]:
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        row = next(csv.reader(f), [])
    return [c.strip() for c in row]


def dataset_paths(skup: str) -> Tuple[Path, Path]:
    """Vraca putanje lijeve i desne tabele za demo skup ili uploadovani par."""
    for d in DEMO_SETS:
        if d["id"] == skup:
            return DEMO / d["lijeva"], DEMO / d["desna"]
    if TOKEN_RE.match(skup):
        base = WORK / skup
        meta = base / "meta.json"
        if meta.exists():
            m = json.loads(meta.read_text())
            return base / "L" / m["lijeva"], base / "R" / m["desna"]
    raise HTTPException(404, "Nepoznat skup podataka")


@app.get("/api/demo")
def list_demo():
    out = []
    for d in DEMO_SETS:
        l, r = DEMO / d["lijeva"], DEMO / d["desna"]
        ok = l.exists() and r.exists()
        out.append({**d, "dostupno": ok,
                    "kolone_lijevo": read_header(l) if ok else [],
                    "kolone_desno": read_header(r) if ok else []})
    return out


class GenerateReq(BaseModel):
    manje: bool = True


@app.post("/api/demo/generisi")
def generate_demo(req: GenerateReq):
    cmd = [sys.executable, str(GEN), "--izlaz", str(DEMO)] + (["--manje"] if req.manje else [])
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if p.returncode != 0:
        raise HTTPException(500, p.stderr or "Generisanje nije uspjelo")
    return list_demo()


@app.post("/api/upload")
async def upload(lijeva: UploadFile = File(...), desna: UploadFile = File(...)):
    token = uuid.uuid4().hex
    base = WORK / token
    names = {}
    for side, up in (("L", lijeva), ("R", desna)):
        name = Path(up.filename or f"{side}.csv").name or f"{side}.csv"
        (base / side).mkdir(parents=True, exist_ok=True)
        with open(base / side / name, "wb") as f:
            shutil.copyfileobj(up.file, f)
        names[side] = name
    (base / "meta.json").write_text(json.dumps({"lijeva": names["L"], "desna": names["R"]}))
    l, r = dataset_paths(token)
    return {"id": token, "lijeva": names["L"], "desna": names["R"],
            "kolone_lijevo": read_header(l), "kolone_desno": read_header(r)}


class JoinReq(BaseModel):
    skup: str
    kljuc: str
    kljuc_desno: Optional[str] = None
    algoritam: str = "auto"
    nastavi: bool = False
    samo_broj: bool = False
    uporedi: bool = False


@app.post("/api/spoji")
def join(req: JoinReq):
    if not BIN.exists():
        raise HTTPException(500, f"Ne postoji {BIN}. Pokrenite: cmake --build build")
    if req.algoritam not in ("auto", "sekvencijalni", "radix", "taskovi"):
        raise HTTPException(400, "Nepoznat algoritam")
    l, r = dataset_paths(req.skup)
    rid = uuid.uuid4().hex
    out = WORK / f"rezultat_{rid}.csv"
    WORK.mkdir(parents=True, exist_ok=True)

    cmd = [str(BIN), str(l), str(r), "--kljuc", req.kljuc, "--json", "--algoritam", req.algoritam]
    if req.kljuc_desno:
        cmd += ["--kljuc-desno", req.kljuc_desno]
    if req.samo_broj:
        cmd.append("--samo-broj")
    elif req.uporedi:
        cmd.append("--uporedi")
    else:
        cmd += ["--izlaz", str(out)]
    if req.nastavi:
        cmd.append("--nastavi")

    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        raise HTTPException(504, "Spajanje traje predugo (vise od 15 minuta)")
    try:
        res = json.loads(p.stdout)
    except json.JSONDecodeError:
        raise HTTPException(500, (p.stderr or p.stdout or "Neocekivan izlaz programa")[:2000])

    if res.get("status") == "ok" and out.exists():
        with open(out, newline="", encoding="utf-8", errors="replace") as f:
            rd = csv.reader(f)
            cols = next(rd, [])
            rows = [row for _, row in zip(range(PREVIEW_ROWS), rd)]
        res["pregled"] = {"kolone": cols, "redovi": rows}
        res["rezultat_id"] = rid
        res["velicina_bajta"] = out.stat().st_size
    return res


@app.get("/api/preuzmi/{rid}")
def download(rid: str):
    if not TOKEN_RE.match(rid):
        raise HTTPException(404, "Nepoznat rezultat")
    path = WORK / f"rezultat_{rid}.csv"
    if not path.exists():
        raise HTTPException(404, "Rezultat vise ne postoji")
    return FileResponse(path, media_type="text/csv", filename="rezultat.csv")


if DIST.exists():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="web")
else:
    @app.get("/")
    def no_ui():
        return {"poruka": "React aplikacija nije izgradjena. Pokrenite: cd ui/web && npm install && npm run build"}


if __name__ == "__main__":
    print("hashjoin UI: http://localhost:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)