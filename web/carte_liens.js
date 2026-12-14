// carte_liens.js — ajoute les accès à la page Carte : un bouton « Carte » à côté de chaque analyse
// de l'accueil, et un lien « Carte » à côté de « ← Menu » dans la visionneuse. Ajouté par app.py.
(function () {
  "use strict";
  const liste = document.getElementById("liste");
  if (liste) {
    const st = document.createElement("style");
    st.textContent = "li.item a.v2d-carte{flex:0 0 auto;align-items:center;padding:6px 14px;font-weight:500;font-size:14px}"
      + "li.item a.v2d-carte.place{border-color:var(--ok,#2f7d55)}";
    document.head.appendChild(st);
    let places = {};
    fetch("/api/liste").then((r) => r.json()).then((l) => { l.forEach((a) => (places[a.slug] = a.place)); ajouter(); }).catch(() => {});
    const ajouter = () => liste.querySelectorAll("li.item").forEach((li) => {
      if (li.querySelector("a.v2d-carte")) return;
      const a = li.querySelector('a[href*="/viewer/"]'), m = a && a.getAttribute("href").match(/^\/analyses\/([^/]+)\/viewer\//);
      if (!m) return;
      if (!a.getAttribute("href").includes("?")) a.setAttribute("href", a.getAttribute("href") + "?v=34");   // jamais l'ancienne visionneuse en mémoire
      const c = document.createElement("a");
      c.className = "v2d-carte" + (places[m[1]] ? " place" : "");
      c.href = "/analyses/" + m[1] + "/carte/"; c.textContent = "Carte";
      c.title = places[m[1]] ? "Tracé déjà placé sur la carte" : "Placer le tracé sur une carte";
      a.after(c);
    });
    new MutationObserver(ajouter).observe(liste, { childList: true });
    ajouter();
    return;
  }
  if (!/\/viewer\/(index\.html)?$/.test(location.pathname)) return;
  const menu = [...document.querySelectorAll("a, button")].find((e) => /Menu/.test(e.textContent));
  const c = document.createElement("a");
  c.href = "../carte/"; c.textContent = "Carte"; c.title = "Placer le tracé sur une carte réelle";
  if (menu) {
    c.className = menu.className; c.setAttribute("style", (menu.getAttribute("style") || "") + ";text-decoration:none;margin-left:6px");
    menu.after(c);
  } else {
    Object.assign(c.style, { position: "fixed", left: "12px", bottom: "12px", zIndex: 50, padding: "6px 12px", borderRadius: "6px",
      font: "500 13px system-ui, sans-serif", background: "rgba(30,30,30,.85)", color: "#fff", textDecoration: "none" });
    document.body.appendChild(c);
  }
})();
