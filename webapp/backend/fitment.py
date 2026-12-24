"""The "fits" text of a catalogue row -> cars with years.

Shops write it in two ways, and several cars are separated by ";":
    "Toyota Camry 2020-2024; Toyota Corolla 2022-2024"      make, model, years
    "2007-2016 Nissan Altima"                               years, make, model
Anything else ("2002-2012 for Dodge Jeep 3.7L V6") is not guessed: it stays a note. When the years come
first the text is usually a listing title, so there the model may have at most two plain words.
"""
import re

MAKES = sorted((
    "Acura", "Alfa Romeo", "Audi", "BMW", "Buick", "Cadillac", "Chevrolet", "Chevy", "Chrysler", "Citroen", "Daewoo",
    "Daihatsu", "Dodge", "Fiat", "Ford", "GMC", "Honda", "Hummer", "Hyundai", "Infiniti", "Isuzu", "Jaguar", "Jeep",
    "Kia", "Land Rover", "Lexus", "Lincoln", "Mazda", "Mercedes-Benz", "Mercury", "MG", "Mini", "Mitsubishi",
    "Nissan", "Opel", "Peugeot", "Pontiac", "Porsche", "Ram", "Renault", "Saab", "Saturn", "Scion", "SsangYong",
    "Subaru", "Suzuki", "Tesla", "Toyota", "Volkswagen", "Volvo"), key=len, reverse=True)
SAME_MAKE = {"Chevy": "Chevrolet"}
_YEARS = r"(?P<y0>(?:19|20)\d\d)\s*-\s*(?P<y1>(?:19|20)\d\d)"
_CAR = rf"(?P<make>{'|'.join(re.escape(m) for m in MAKES)})\s+(?P<model>[A-Za-z0-9][\w\- ]{{0,38}}?)"
_FORMS = (re.compile(rf"^{_CAR}\s+{_YEARS}$", re.I), re.compile(rf"^{_YEARS}\s+{_CAR}$", re.I))
_OTHER_MAKES = "|".join(re.escape(m) for m in MAKES if m != "Ram")
_TITLE_WORDS = re.compile(rf"\b(with|without|set|kit|valve|and|for|models?|{_OTHER_MAKES})\b", re.I)


def _one_car(text):
    for years_first, form in enumerate(_FORMS):
        m = form.match(text.strip())
        if m and years_first and (len(m["model"].split()) > 2 or _TITLE_WORDS.search(m["model"])):
            return None
        if m and int(m["y0"]) <= int(m["y1"]):
            make = next(x for x in MAKES if x.lower() == m["make"].lower())
            return SAME_MAKE.get(make, make), m["model"].strip(), int(m["y0"]), int(m["y1"])
    return None


def parse_fits(text):
    """([(make, model, year_from, year_to), ...], note). All cars are understood, or it is all a note."""
    items = [x for x in str(text or "").split(";") if x.strip()]
    cars = [_one_car(x) for x in items]
    if items and all(cars):
        return cars, ""
    return [], str(text or "").strip()


def fits_text(rows, note=""):
    """The opposite: database rows -> the text a shop writes in its CSV file."""
    cars = "; ".join(f"{r['make']} {r['model']} {r['year_from']}-{r['year_to']}" for r in rows)
    return cars or note
