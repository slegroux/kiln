// The gallery's tiles, filters and lightbox, on top of the cards in gallery.qmd.
//
// docs/_gallery.lua has already turned each card into a tile at render time: tagged with
// its filters (data-tags), badged, and its video unloaded (preload="none"). The video keeps
// its controls and sound there, so the cards work without this script; this script makes
// each one a muted, looping tile with no controls, plays it only while it is on screen, filters the tiles,
// and opens a card in a lightbox: its video from the start with sound and controls, and the
// card's own text, credit and links. Readers who ask for reduced motion get posters only.
(function () {
  "use strict";

  var root = document.documentElement;
  var cards = Array.prototype.slice.call(document.querySelectorAll(".gallery-card[data-tags]"));
  if (!cards.length || !root.classList.contains("kiln-gallery-js")) return;
  if (typeof HTMLDialogElement !== "function") {
    root.classList.remove("kiln-gallery-js"); // an old browser: keep the cards as written
    return;
  }

  var motion = window.matchMedia("(prefers-reduced-motion: reduce)");
  var hover = window.matchMedia("(hover: hover) and (pointer: fine)");
  var still = function () { return motion.matches; };
  var boxOpen = false;

  // --- Playing tiles while they are on screen -------------------------------------------

  var onScreen = new Set();

  function play(video) {
    if (still() || boxOpen) return;
    var started = video.play(); // the first play() loads it: preload="none" until then
    if (started && started.catch) started.catch(function () {});
  }

  function pause(video) {
    if (!video.paused) video.pause();
  }

  var watcher = "IntersectionObserver" in window && new IntersectionObserver(function (entries) {
    entries.forEach(function (entry) {
      var video = entry.target;
      if (entry.isIntersecting) {
        onScreen.add(video);
        play(video);
      } else {
        onScreen.delete(video);
        pause(video);
      }
    });
  }, { threshold: 0.35 });

  var tiles = cards.map(function (card) {
    var title = card.querySelector("h3");
    var name = title ? title.textContent.trim() : "this scene";
    var video = card.querySelector(".gallery-media video");
    var picture = video ? null : card.querySelector(".gallery-media img");

    if (video) {
      video.removeAttribute("controls");
      video.controls = false;
      video.setAttribute("muted", "");
      video.muted = true;
      video.loop = true;
      video.setAttribute("aria-hidden", "true");
      video.tabIndex = -1;
      if (watcher) watcher.observe(video);
      card.addEventListener("mouseenter", function () { if (hover.matches) play(video); });
      card.addEventListener("mouseleave", function () { if (!onScreen.has(video)) pause(video); });
    }
    if (picture && !picture.alt) picture.alt = name;

    var open = document.createElement("button");
    open.type = "button";
    open.className = "gallery-open";
    open.setAttribute("aria-haspopup", "dialog");
    open.setAttribute("aria-label", "Open " + name + (video && video.hasAttribute("data-sound") ? ", with sound" : ""));
    open.addEventListener("click", function () { show(tile, open); });
    card.appendChild(open);

    var tile = { card: card, name: name, video: video, picture: picture };
    return tile;
  });

  // Reduced motion can change while the page is open.
  motion.addEventListener("change", function () {
    tiles.forEach(function (t) {
      if (!t.video) return;
      if (still()) pause(t.video);
      else if (onScreen.has(t.video)) play(t.video);
    });
  });

  // --- Filters ---------------------------------------------------------------------------

  var buttons = Array.prototype.slice.call(document.querySelectorAll(".gallery-filter[data-filter]"));
  var status = document.querySelector(".gallery-status");
  var themes = Array.prototype.slice.call(document.querySelectorAll("section.gallery-theme"));
  var keys = buttons.map(function (b) { return b.dataset.filter; });

  function select(key) {
    if (keys.indexOf(key) < 0) key = "all";
    var shown = 0;
    buttons.forEach(function (b) { b.setAttribute("aria-pressed", String(b.dataset.filter === key)); });
    cards.forEach(function (card) {
      var match = key === "all" || card.dataset.tags.split(" ").indexOf(key) >= 0;
      card.hidden = !match;
      if (match) shown += 1;
    });
    themes.forEach(function (section) {
      section.hidden = !section.querySelector(".gallery-card:not([hidden])");
    });
    if (status) {
      var label = buttons.filter(function (b) { return b.dataset.filter === key; })[0];
      var what = key === "all" ? "all scenes" : label.firstChild.textContent.trim();
      status.textContent = "Showing " + shown + (shown === 1 ? " scene: " : " scenes: ") + what + ".";
    }
    return key;
  }

  buttons.forEach(function (b) {
    b.addEventListener("click", function () {
      var key = select(b.dataset.filter);
      // The filter is part of the address, so a filtered gallery can be linked to.
      var url = location.pathname + location.search + (key === "all" ? "" : "#" + key);
      history.replaceState(null, "", url);
    });
  });

  // Deep links: #sound (a theme) or #remixes selects that filter; #shoal (a card) makes sure
  // its card is shown. A link to a theme scrolls to its heading as before.
  function follow() {
    var id;
    try {
      id = decodeURIComponent(location.hash.slice(1));
    } catch (e) {
      id = location.hash.slice(1); // a malformed escape: use it as written
    }
    if (keys.indexOf(id) >= 0) {
      select(id);
      var target = document.getElementById(id) || document.querySelector(".gallery-filters");
      if (target) target.scrollIntoView();
      return;
    }
    var card = id && document.getElementById(id);
    if (card && card.hidden) select("all");
  }
  // --- Lightbox --------------------------------------------------------------------------

  var box = document.createElement("dialog");
  box.className = "gallery-box";
  box.setAttribute("aria-labelledby", "gallery-box-title");
  box.innerHTML =
    '<div class="gallery-box-frame">' +
    '<div class="gallery-box-media"></div>' +
    '<div class="gallery-box-text">' +
    '<h2 id="gallery-box-title" class="gallery-box-title"></h2>' +
    '<div class="gallery-box-badges"></div>' +
    '<div class="gallery-box-credit"></div>' +
    '<p class="gallery-box-links"></p>' +
    '<div class="gallery-box-body"></div>' +
    "</div>" +
    '<button type="button" class="gallery-box-close" aria-label="Close">' +
    '<svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true" focusable="false">' +
    '<path d="M6 6l12 12M18 6L6 18" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"/></svg>' +
    "</button>" +
    "</div>";
  document.body.appendChild(box);

  var part = function (name) { return box.querySelector(".gallery-box-" + name); };
  var media = part("media");
  var opener = null;
  var player = null;

  // The card's children that only the grid needs; the rest is the lightbox's text.
  var GRID_ONLY = "h3, .gallery-badges, .gallery-media, .gallery-open, .remix-credit";

  function link(href, text, external) {
    var a = document.createElement("a");
    a.href = href;
    a.className = "gallery-box-link";
    a.textContent = text;
    if (external) a.rel = "noopener";
    return a;
  }

  // Its source on GitHub, and the tutorial it names (else the first one it links).
  function links(card) {
    var anchors = Array.prototype.slice.call(card.querySelectorAll("a[href]"));
    var source = anchors.filter(function (a) {
      return /github\.com\/slegroux\/kiln\/blob\/main\/examples\/[\w]+\.py$/.test(a.href) && !/\/_/.test(a.pathname);
    })[0];
    var tutorials = anchors.filter(function (a) { return /tutorials\/[\w-]+\.html/.test(a.getAttribute("href")); });
    var tutorial = tutorials.filter(function (a) { return /tutorial/i.test(a.textContent); })[0] || tutorials[0];
    var out = [];
    if (source) out.push(link(source.href, "Source: " + source.textContent.trim().replace(/^examples\//, ""), true));
    if (tutorial) {
      var text = tutorial.textContent.trim();
      out.push(link(tutorial.getAttribute("href"), /tutorial/i.test(text) ? text.charAt(0).toUpperCase() + text.slice(1) : "Tutorial: " + text));
    }
    return out;
  }

  function show(tile, from) {
    var card = tile.card;
    opener = from;
    boxOpen = true;
    tiles.forEach(function (t) { if (t.video) pause(t.video); });

    part("title").textContent = tile.name;
    part("badges").innerHTML = "";
    var badges = card.querySelector(".gallery-badges");
    if (badges) part("badges").appendChild(badges.cloneNode(true));
    part("credit").innerHTML = "";
    var credit = card.querySelector(".remix-credit");
    if (credit) part("credit").appendChild(credit.cloneNode(true));
    part("links").replaceChildren.apply(part("links"), links(card));

    var body = part("body");
    body.innerHTML = "";
    Array.prototype.forEach.call(card.children, function (child) {
      if (child.matches(GRID_ONLY)) return;
      var copy = child.cloneNode(true);
      copy.removeAttribute("id");
      copy.querySelectorAll("[id]").forEach(function (el) { el.removeAttribute("id"); });
      body.appendChild(copy);
    });
    body.scrollTop = 0;

    media.innerHTML = "";
    if (tile.video) {
      var source = tile.video.querySelector("source");
      player = document.createElement("video");
      player.controls = true;
      player.loop = true;
      player.playsInline = true;
      player.preload = "auto";
      player.poster = tile.video.getAttribute("poster");
      player.width = tile.video.width;
      player.height = tile.video.height;
      player.src = source ? source.getAttribute("src") : tile.video.currentSrc;
      player.setAttribute("aria-label", tile.name);
      media.appendChild(player);
    } else if (tile.picture) {
      var img = document.createElement("img");
      img.src = tile.picture.getAttribute("src");
      img.alt = tile.name;
      media.appendChild(img);
    }

    root.classList.add("gallery-box-locked");
    box.showModal();
    part("close").focus();
    if (player && !still()) {
      // Opened by a click or a key, so it may play with sound. Only this video has sound.
      player.muted = false;
      player.currentTime = 0;
      var started = player.play();
      if (started && started.catch) started.catch(function () {});
    }
  }

  function close() {
    if (box.open) box.close();
  }

  box.addEventListener("close", function () {
    if (player) {
      player.pause();
      player.removeAttribute("src");
      player.load(); // let go of the file, so nothing keeps sounding
      player = null;
    }
    media.innerHTML = "";
    boxOpen = false;
    root.classList.remove("gallery-box-locked");
    onScreen.forEach(play);
    if (opener && document.contains(opener)) opener.focus();
    opener = null;
  });

  part("close").addEventListener("click", close);

  // A click on the backdrop (the dialog itself, around the frame) closes it.
  // (Both the press and the click must be on the backdrop, so a text-selection drag that
  // ends there does not close it.)
  var pressed = null;
  box.addEventListener("mousedown", function (event) { pressed = event.target; });
  box.addEventListener("click", function (event) {
    if (event.target === box && pressed === box) close();
    pressed = null;
  });

  // Tab and Shift+Tab stay inside the lightbox while it is open.
  box.addEventListener("keydown", function (event) {
    if (event.key !== "Tab") return;
    var focusable = Array.prototype.slice.call(
      box.querySelectorAll("a[href], button, video[controls], [tabindex]:not([tabindex='-1'])")
    ).filter(function (el) { return el.offsetParent !== null || el === document.activeElement; });
    if (!focusable.length) return;
    var first = focusable[0];
    var last = focusable[focusable.length - 1];
    if (event.shiftKey && document.activeElement === first) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && document.activeElement === last) {
      event.preventDefault();
      first.focus();
    }
  });

  // Deep links last, once the lightbox exists.
  window.addEventListener("hashchange", follow);
  if (location.hash) follow();
})();
