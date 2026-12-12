"""Alertes de pression offensive en direct, exécutées par GitHub Actions (sans le téléphone)."""
import json, math, os, sys, unicodedata, urllib.request

API = os.environ.get("API_BASE", "https://v3.football.api-sports.io")
NTFY = os.environ.get("NTFY_URL", "https://ntfy.sh")
CLE, SUJET = os.environ.get("API_FOOTBALL_KEY", ""), os.environ.get("NTFY_TOPIC", "")
ETAT = os.environ.get("ETAT_PATH", "live_state.json")
LIGUES = [39, 40, 41, 42, 43, 179, 180, 183, 184, 78, 79, 135, 136, 140, 141, 61, 62, 88, 144, 94, 203, 197]
PRIOR = [1.4, 1.1]   # buts attendus génériques (domicile, extérieur)

def appel(chemin):
    r = urllib.request.Request(f"{API}/{chemin}", headers={"x-apisports-key": CLE})
    d = json.load(urllib.request.urlopen(r, timeout=30))
    if d.get("errors"):
        raise RuntimeError(str(d["errors"]))
    return d["response"]

def norm(s):
    return "".join(c for c in unicodedata.normalize("NFD", s.lower()) if unicodedata.category(c) != "Mn")

def notifier(titre, message):
    corps = json.dumps({"topic": SUJET, "title": titre, "message": message, "priority": 4, "tags": ["soccer"]}).encode()
    req = urllib.request.Request(NTFY, data=corps, headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=30).read()

def stat(a, t):
    for s in a:
        if str(s["type"]).lower() == t and s["value"] is not None:
            try:
                return float(str(s["value"]).rstrip("%"))
            except ValueError:
                return None
    return None

def instantane(st):
    out = []
    for s in st:
        a = s["statistics"]
        out.append({"id": s["team"]["id"], "nom": s["team"]["name"], "sot": stat(a, "shots on goal") or 0,
                    "tot": stat(a, "total shots") or 0, "cor": stat(a, "corner kicks") or 0,
                    "xg": stat(a, "expected_goals"), "da": stat(a, "dangerous attacks")})
    return out

def exg(s):
    return s["xg"] if s["xg"] is not None else 0.30 * s["sot"] + 0.04 * max(0, s["tot"] - s["sot"]) + 0.03 * s["cor"]

def pression(histo, t, snap, seuil):
    ref = next((h for h in histo if 4 <= t - h["t"] <= 16), None)
    if not ref:
        return None
    w = t - ref["t"]
    res = []
    for i, s in enumerate(snap):
        r = next((x for x in ref["snap"] if x["id"] == s["id"]), ref["snap"][i])
        dda = min(30, s["da"] - r["da"]) if s["da"] is not None and r["da"] is not None else 0
        p = exg(s) - exg(r) + 0.01 * dda
        taux = 0.5 * p * 10 / w + 0.5 * PRIOR[i] * 10 / 93
        res.append({"nom": s["nom"], "id": s["id"], "p": p, "proba": 1 - math.exp(-taux)})
    return w, [x for i, x in enumerate(res) if x["p"] >= seuil and x["p"] >= 1.5 * res[1 - i]["p"]]

def main():
    if not CLE or not SUJET:
        sys.exit("Secrets API_FOOTBALL_KEY et NTFY_TOPIC requis.")
    conf = json.load(open("suivi.json", encoding="utf-8"))
    noms = [norm(n) for n in conf.get("equipes", [])]
    if not noms and not conf.get("tout_suivre"):
        print("Aucune équipe à suivre dans suivi.json."); return
    try:
        etat = json.load(open(ETAT, encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        etat = {}
    snaps, alertes = etat.get("snaps", {}), etat.get("alertes", {})
    lives = [f for f in appel("fixtures?live=all") if f["league"]["id"] in LIGUES]
    actifs = set()
    for f in lives:
        fid, t = str(f["fixture"]["id"]), f["fixture"]["status"]["elapsed"] or 0
        h, a = f["teams"]["home"]["name"], f["teams"]["away"]["name"]
        if not (conf.get("tout_suivre") or any(n in norm(h) or n in norm(a) for n in noms)):
            continue
        if t == 0 or f["fixture"]["status"]["short"] == "HT":
            continue
        actifs.add(fid)
        snap = instantane(appel(f"fixtures/statistics?fixture={fid}"))
        if len(snap) != 2:
            continue
        histo = snaps.get(fid, [])
        r = pression(histo, t, snap, conf.get("seuil", 0.40))
        histo.append({"t": t, "snap": snap}); snaps[fid] = histo[-6:]
        if not r:
            continue
        w, declenche = r
        for x in declenche:
            cle = f"{fid}-{x['id']}"
            if cle in alertes and t - alertes[cle] < 10:
                continue
            alertes[cle] = t
            g = f["goals"]
            notifier(f"Pression : {x['nom']} ({t}')",
                     f"xG {x['p']:+.2f} en {w} min, environ {round(x['proba'] * 100)} % de marquer d'ici 10 min. "
                     f"{h} {g['home'] or 0}-{g['away'] or 0} {a}")
            print("alerte", x["nom"], t)
    etat = {"snaps": {k: v for k, v in snaps.items() if k in actifs},
            "alertes": {k: v for k, v in alertes.items() if k.split("-")[0] in actifs}}
    json.dump(etat, open(ETAT, "w", encoding="utf-8"))
    print(len(lives), "match(s) live,", len(actifs), "suivi(s)")

if __name__ == "__main__":
    main()
