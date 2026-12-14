#!/usr/bin/env python3
"""Generise demo CSV tabele za alat hashjoin.

Pokretanje (iz korijena projekta):
    python3 tools/generate_demo_data.py            # u folder demo/
    python3 tools/generate_demo_data.py --manje    # 10 puta manje redova

Scenariji:
  kupci.csv x narudzbe.csv        uniformno, dio narudzbi nema kupca
  korisnici.csv x logovi.csv      neravnomjerno (Zipf): nekoliko korisnika pravi vecinu zahtjeva,
                                  ali svaki log ima tacno jednog korisnika (1 par po redu)
  ponude.csv x stavke.csv         neravnomjerno sa obje strane (Zipf): popularni proizvodi imaju
                                  mnogo ponuda i mnogo stavki, pa jedan red daje stotine parova
  odjeli.csv x zaposlenici.csv    mali primjer sa tekstualnim kljucem (sifra odjela)
"""

import argparse
import bisect
import csv
import itertools
import os
import random

IMENA = ["Amer", "Amina", "Amil", "Lejla", "Haris", "Selma", "Tarik", "Emina", "Kenan", "Ajla",
         "Mirza", "Dzenana", "Adnan", "Lamija", "Edin", "Merima", "Damir", "Belma", "Nedim", "Sara"]
GRADOVI = ["Sarajevo", "Mostar", "Tuzla", "Zenica", "Bihac", "Banja Luka", "Travnik", "Brcko"]
DRZAVE = ["BA", "HR", "RS", "DE", "AT", "SI", "ME", "TR"]
STRANICE = ["/", "/prijava", "/korpa", "/proizvod", "/pretraga", "/profil", "/placanje", "/kontakt"]


def zipf_sampler(n, theta, rng):
    """Vraca funkciju koja bira kljuc 1..n po Zipfovoj raspodjeli (kao DataGenerator::generate_zipfian)."""
    tezine = [1.0 / (i ** theta) for i in range(1, n + 1)]
    kum = list(itertools.accumulate(tezine))
    ukupno = kum[-1]
    return lambda: bisect.bisect_left(kum, rng.random() * ukupno) + 1


def pisi(putanja, zaglavlje, redovi):
    with open(putanja, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(zaglavlje)
        w.writerows(redovi)
    print(f"  {putanja}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--izlaz", default="demo")
    ap.add_argument("--manje", action="store_true", help="10 puta manje redova")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    k = 10 if a.manje else 1
    rng = random.Random(a.seed)
    os.makedirs(a.izlaz, exist_ok=True)
    print("Generisem demo podatke:")

    # 1) Kupci x narudzbe: ravnomjerno. Narudzbe biraju kupca iz malo sireg opsega,
    #    pa oko 5% narudzbi pokazuje na kupca kojeg nema (los podatak).
    n_kupaca, n_narudzbi = 100_000 // k, 1_000_000 // k
    pisi(os.path.join(a.izlaz, "kupci.csv"), ["kupac_id", "ime", "grad"],
         ((i, rng.choice(IMENA), rng.choice(GRADOVI)) for i in range(1, n_kupaca + 1)))
    pisi(os.path.join(a.izlaz, "narudzbe.csv"), ["narudzba_id", "kupac_id", "iznos_km", "datum"],
         ((i, rng.randint(1, int(n_kupaca * 1.05)), round(rng.uniform(5, 500), 2),
           f"2026-{rng.randint(1, 11):02d}-{rng.randint(1, 28):02d}") for i in range(1, n_narudzbi + 1)))

    # 2) Korisnici x logovi: Zipf. Korisnik 1 pravi velik dio svih zahtjeva.
    n_korisnika, n_logova = 50_000 // k, 2_000_000 // k
    pisi(os.path.join(a.izlaz, "korisnici.csv"), ["korisnik_id", "korisnicko_ime", "drzava"],
         ((i, f"{rng.choice(IMENA).lower()}{i}", rng.choice(DRZAVE)) for i in range(1, n_korisnika + 1)))
    biraj = zipf_sampler(n_korisnika, 1.1, rng)
    pisi(os.path.join(a.izlaz, "logovi.csv"), ["log_id", "korisnik_id", "stranica", "trajanje_ms"],
         ((i, biraj(), rng.choice(STRANICE), rng.randint(5, 2000)) for i in range(1, n_logova + 1)))

    # 3) Ponude x stavke narudzbi: Zipf sa obje strane. Popularan proizvod ima mnogo
    #    ponuda (razliciti prodavci) i mnogo stavki narudzbi, pa je rezultat
    #    "svaka stavka sa svakom ponudom istog proizvoda" mnogo veci od ulaza.
    #    Pune velicine daju oko 10 miliona parova (oko 340 MB CSV), sa --manje oko 100 hiljada.
    n_proizvoda, n_ponuda, n_stavki = 5_000, 8_000 // k, 32_000 // k
    biraj_p = zipf_sampler(n_proizvoda, 1.1, rng)
    pisi(os.path.join(a.izlaz, "ponude.csv"), ["ponuda_id", "proizvod_id", "prodavac", "cijena_km"],
         ((i, biraj_p(), f"prodavac{rng.randint(1, 300)}", round(rng.uniform(1, 300), 2))
          for i in range(1, n_ponuda + 1)))
    pisi(os.path.join(a.izlaz, "stavke.csv"), ["stavka_id", "proizvod_id", "kolicina"],
         ((i, biraj_p(), rng.randint(1, 5)) for i in range(1, n_stavki + 1)))

    # 4) Odjeli x zaposlenici: mali primjer, tekstualni kljuc.
    odjeli = [("RAZ", "Razvoj", "Sarajevo"), ("PRO", "Prodaja", "Mostar"),
              ("RAC", "Racunovodstvo", "Tuzla"), ("MAR", "Marketing", "Sarajevo")]
    pisi(os.path.join(a.izlaz, "odjeli.csv"), ["sifra_odjela", "naziv", "lokacija"], odjeli)
    zap = [(101, "Amer", 2500, "RAZ"), (102, "Amina", 2300, "PRO"), (103, "Amil", 2700, "RAZ"),
           (104, "Lejla", 1900, "RAC"), (105, "Haris", 2100, "PRO"), (106, "Selma", 2600, "RAZ"),
           (107, "Tarik", 2000, "LOG")]
    pisi(os.path.join(a.izlaz, "zaposlenici.csv"), ["zaposlenik_id", "ime", "plata", "sifra_odjela"], zap)


if __name__ == "__main__":
    main()