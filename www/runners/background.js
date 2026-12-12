// Tâche d'arrière-plan : nouveaux pronostics + alertes de pression offensive en direct.
var API = "https://v3.football.api-sports.io";
var LIGUES = [39, 40, 41, 42, 43, 179, 180, 183, 184, 78, 79, 135, 136, 140, 141, 61, 62, 88, 144, 94, 203, 197];

function mots(s) {
  s = String(s).toLowerCase();
  if (s.normalize) s = s.normalize("NFD");
  return s.replace(/[\u0300-\u036f]/g, "").replace(/\b(fc|afc|cf|sc|ac|as|ss|us|rc|sv|vfb|vfl|fsv|ud|cd|club|de|the)\b/g, " ")
    .replace(/[^a-z0-9 ]/g, " ").split(/\s+/).filter(function (x) { return x; });
}
function memeMot(a, b) { return a === b || (Math.min(a.length, b.length) >= 3 && (a.indexOf(b) === 0 || b.indexOf(a) === 0)); }
function sim(a, b) {
  var x = mots(a), y = mots(b);
  if (!x.length || !y.length) return 0;
  var n = 0;
  x.forEach(function (t) { if (y.some(function (u) { return memeMot(t, u); })) n++; });
  return n / Math.min(x.length, y.length);
}
function lire(a, type) {
  for (var i = 0; i < a.length; i++) {
    if (String(a[i].type).toLowerCase() === type && a[i].value != null) {
      var v = parseFloat(a[i].value);
      return isNaN(v) ? null : v;
    }
  }
  return null;
}
function exg(s) { return s.xg != null ? s.xg : 0.30 * s.sot + 0.04 * Math.max(0, s.tot - s.sot) + 0.03 * s.cor; }
function instantane(st) {
  return st.map(function (s) {
    var a = s.statistics;
    return { id: s.team.id, nom: s.team.name, sot: lire(a, "shots on goal") || 0, tot: lire(a, "total shots") || 0,
             cor: lire(a, "corner kicks") || 0, xg: lire(a, "expected_goals"), da: lire(a, "dangerous attacks") };
  });
}
function lireKV(cle, defaut) {
  var x = CapacitorKV.get(cle);
  if (!x || !x.value) return defaut;
  try { return JSON.parse(x.value); } catch (e) { return defaut; }
}
async function appel(cle, chemin) {
  var r = await fetch(API + "/" + chemin, { headers: { "x-apisports-key": cle } });
  if (!r.ok) throw new Error("HTTP " + r.status);
  var d = await r.json();
  if (d.errors && Object.keys(d.errors).length) throw new Error(JSON.stringify(d.errors));
  return d.response;
}

async function verifierLive() {
  var cfg = lireKV("config", null);
  if (!cfg || !cfg.actif || !cfg.cle) return;
  var h = new Date().getUTCHours();
  if (h < 11 || h > 23) return;                       // économise le quota hors heures de matchs
  var etat = lireKV("liveState", { snaps: {}, alertes: {} });
  var lives = (await appel(cfg.cle, "fixtures?live=all")).filter(function (f) { return LIGUES.indexOf(f.league.id) >= 0; });
  var actifs = {};
  for (var k = 0; k < lives.length; k++) {
    var f = lives[k], fid = String(f.fixture.id), t = f.fixture.status.elapsed || 0;
    var hn = f.teams.home.name, an = f.teams.away.name;
    var suivi = (cfg.suivis || []).indexOf(f.fixture.id) >= 0 ||
      (cfg.equipes || []).some(function (e) { return sim(e, hn) >= 0.5 || sim(e, an) >= 0.5; });
    if (!suivi || t === 0 || f.fixture.status.short === "HT") continue;
    actifs[fid] = true;
    var snap = instantane(await appel(cfg.cle, "fixtures/statistics?fixture=" + fid));
    if (snap.length !== 2) continue;
    var histo = etat.snaps[fid] || [];
    var ref = histo.filter(function (x) { return t - x.t >= 4 && t - x.t <= 16; })[0];
    histo.push({ t: t, snap: snap });
    etat.snaps[fid] = histo.slice(-6);
    if (!ref) continue;
    var w = t - ref.t, prior = [1.4, 1.1], seuil = cfg.seuil || 0.4;
    var res = snap.map(function (s, i) {
      var r0 = ref.snap.filter(function (x) { return x.id === s.id; })[0] || ref.snap[i];
      var dda = s.da != null && r0.da != null ? Math.min(30, s.da - r0.da) : 0;
      var p = exg(s) - exg(r0) + 0.01 * dda;
      return { nom: s.nom, id: s.id, p: p, proba: 1 - Math.exp(-(0.5 * p * 10 / w + 0.5 * prior[i] * 10 / 93)) };
    });
    res.forEach(function (x, i) {
      if (x.p < seuil || x.p < 1.5 * res[1 - i].p) return;
      var cle = fid + "-" + x.id;
      if (etat.alertes[cle] != null && t - etat.alertes[cle] < 10) return;
      etat.alertes[cle] = t;
      CapacitorNotifications.schedule([{
        id: Math.floor(Math.random() * 2000000000),
        title: "Pression : " + x.nom + " (" + t + "')",
        body: "xG +" + x.p.toFixed(2) + " en " + w + " min, environ " + Math.round(x.proba * 100) + " % de marquer d'ici 10 min. " +
              hn + " " + (f.goals.home || 0) + "-" + (f.goals.away || 0) + " " + an
      }]);
    });
  }
  Object.keys(etat.snaps).forEach(function (k2) { if (!actifs[k2]) delete etat.snaps[k2]; });
  Object.keys(etat.alertes).forEach(function (k2) { if (!actifs[k2.split("-")[0]]) delete etat.alertes[k2]; });
  CapacitorKV.set("liveState", JSON.stringify(etat));
}

addEventListener("config", function (resolve, reject, args) {
  try { CapacitorKV.set("config", JSON.stringify(args || {})); resolve(); } catch (e) { reject(e); }
});

addEventListener("checkProno", async function (resolve, reject) {
  try {
    var r = await fetch("__URL__?t=" + Date.now());
    if (r.ok) {
      var d = await r.json();
      var avant = CapacitorKV.get("maj");
      if (avant && avant.value && avant.value !== d.maj) {
        CapacitorNotifications.schedule([{ id: 9001, title: "Pronostics mis à jour",
          body: d.matchs.length + " match(s) à venir. Données du " + d.maj + "." }]);
      }
      CapacitorKV.set("maj", d.maj);
    }
  } catch (e) { console.error(String(e)); }
  try { await verifierLive(); } catch (e) { console.error("live : " + String(e)); }
  resolve();
});
