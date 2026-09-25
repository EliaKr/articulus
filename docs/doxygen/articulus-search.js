/* Ranked symbol search for the Articulus API reference.
 *
 * Replaces Doxygen's flat, alphabetical search box. Data comes from
 * articulus_search_index.js (scripts/doxygen/build_search_index.py): one entry per qualified
 * name with overloads collapsed. Results are ranked by how well the name matches, what kind of
 * symbol it is, how public its namespace is, and how much documentation it carries, so
 * "aba" lists the documented `articulus::aba` first.
 */
(function () {
  'use strict';

  var KIND_WEIGHT = {
    function: 1.0, class: 1.0, struct: 1.0, concept: 1.0, page: 0.9, group: 0.9,
    enum: 0.8, typedef: 0.7, namespace: 0.7, define: 0.5, variable: 0.5, union: 0.8
  };
  var KIND_LABEL = {
    function: 'function', class: 'class', struct: 'struct', concept: 'concept', page: 'page',
    group: 'group', enum: 'enum', typedef: 'typedef', namespace: 'namespace',
    define: 'macro', variable: 'variable', union: 'union'
  };
  var MAX_RESULTS = 15;

  function splitQualified(q) {
    var i = q.lastIndexOf('::');
    return i < 0 ? { scope: '', name: q } : { scope: q.slice(0, i), name: q.slice(i + 2) };
  }

  // Words inside identifiers: snake_case and camelCase boundaries.
  function words(name) {
    return name.replace(/([a-z0-9])([A-Z])/g, '$1_$2').toLowerCase().split(/[_\W]+/)
      .filter(Boolean);
  }

  function prepare(index) {
    return index.map(function (e) {
      var parts = splitQualified(e.q);
      var scopeDepth = parts.scope ? parts.scope.split('::').length : 0;
      // articulus::aba is the "main" symbol; articulus::simd::aba, articulus::cuda::aba and
      // class members follow; anything deeper is weaker still.
      var scopeWeight = Math.max(0.55, 1 - 0.12 * Math.max(0, scopeDepth - 1));
      if (/^articulus::(simd|cuda)($|::)/.test(e.q)) { scopeWeight = Math.min(scopeWeight, 0.85); }
      var documented = Math.min(30, e.d / 100) + (e.b ? 15 : 0);
      return {
        e: e, name: parts.name, scope: parts.scope, lname: parts.name.toLowerCase(),
        lq: e.q.toLowerCase(), words: words(parts.name), lbrief: (e.b || '').toLowerCase(),
        weight: (KIND_WEIGHT[e.k] || 0.5) * scopeWeight, documented: documented
      };
    });
  }

  function scoreOne(item, tokens, whole) {
    var s = 0;
    if (item.lname === whole) { s = 1000; }
    else if (item.lname.indexOf(whole) === 0) { s = 600 - Math.min(100, item.lname.length - whole.length); }
    else {
      var total = 0;
      for (var i = 0; i < tokens.length; ++i) {
        var t = tokens[i], best = 0;
        if (item.words.indexOf(t) >= 0) { best = 400; }
        else if (item.words.some(function (w) { return w.indexOf(t) === 0; })) { best = 300; }
        else if (item.lname.indexOf(t) >= 0) { best = 220; }
        else if (item.lq.indexOf(t) >= 0) { best = 120; }
        else if (item.lbrief.indexOf(t) >= 0) { best = 40; }
        if (best === 0) { return 0; }
        total += best;
      }
      s = total / tokens.length;
    }
    return s * item.weight + item.documented;
  }

  function search(items, query) {
    var whole = query.toLowerCase().replace(/\s+/g, '');
    var tokens = query.toLowerCase().split(/[\s:]+/).filter(Boolean);
    if (!tokens.length) { return []; }
    var scored = [];
    for (var i = 0; i < items.length; ++i) {
      var sc = scoreOne(items[i], tokens, whole);
      if (sc > 0) { scored.push({ item: items[i], score: sc }); }
    }
    scored.sort(function (a, b) {
      return b.score - a.score || a.item.e.q.length - b.item.e.q.length ||
        (a.item.e.q < b.item.e.q ? -1 : 1);
    });
    return scored.slice(0, MAX_RESULTS);
  }

  function escapeHtml(t) {
    return t.replace(/[&<>"]/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c];
    });
  }

  function highlight(name, query) {
    var q = query.trim();
    var i = q ? name.toLowerCase().indexOf(q.toLowerCase()) : -1;
    if (i < 0) { return escapeHtml(name); }
    return escapeHtml(name.slice(0, i)) + '<mark>' + escapeHtml(name.slice(i, i + q.length)) +
      '</mark>' + escapeHtml(name.slice(i + q.length));
  }

  function init() {
    if (!window.ARTICULUS_SEARCH_INDEX) { return; }
    var field = document.getElementById('MSearchField');
    if (!field) { return; }

    // Drop Doxygen's handlers by replacing the input, and hide its result window.
    var fresh = field.cloneNode(true);
    ['onkeyup', 'onkeydown', 'onfocus', 'onblur', 'onchange', 'oninput'].forEach(function (a) {
      fresh.removeAttribute(a);
    });
    field.parentNode.replaceChild(fresh, field);
    field = fresh;
    field.setAttribute('autocomplete', 'off');
    field.setAttribute('placeholder', 'Search symbols and pages');
    var doxygenResults = document.getElementById('MSearchResultsWindow');
    if (doxygenResults) { doxygenResults.style.display = 'none'; }
    var selectWindow = document.getElementById('MSearchSelectWindow');
    if (selectWindow) { selectWindow.style.display = 'none'; }
    var selectButton = document.getElementById('MSearchSelect');
    if (selectButton) { selectButton.style.display = 'none'; }
    var closeButton = document.getElementById('MSearchClose');
    if (closeButton) {
      closeButton.removeAttribute('href');
      closeButton.style.display = 'none';
    }

    var items = prepare(window.ARTICULUS_SEARCH_INDEX);
    var box = document.getElementById('MSearchBox') || field.parentNode;
    var panel = document.createElement('div');
    panel.id = 'articulus-search-results';
    panel.setAttribute('role', 'listbox');
    panel.hidden = true;
    document.body.appendChild(panel); // body, so the sidebar's overflow cannot clip it

    var results = [], active = -1;

    function place() {
      var r = field.getBoundingClientRect();
      panel.style.top = (r.bottom + 6) + 'px';
      panel.style.left = Math.max(8, r.left) + 'px';
      panel.style.width = Math.min(600, window.innerWidth - 16) + 'px';
    }

    function render(query) {
      place();
      results = search(items, query);
      active = results.length ? 0 : -1;
      if (!query.trim()) { panel.hidden = true; return; }
      if (!results.length) {
        panel.innerHTML = '<div class="as-empty">No matches for <b>' + escapeHtml(query) + '</b></div>';
        panel.hidden = false;
        return;
      }
      panel.innerHTML = results.map(function (r, i) {
        var e = r.item.e;
        var overloads = e.n > 1 ? '<span class="as-badge">' + e.n + ' overloads</span>' : '';
        var brief = e.b ? '<div class="as-brief">' + escapeHtml(e.b.length > 130 ? e.b.slice(0, 127) + '…' : e.b) + '</div>' : '';
        return '<a class="as-item' + (i === 0 ? ' as-active' : '') + '" role="option" href="' + e.u + '">' +
          '<div class="as-line"><span class="as-kind as-kind-' + e.k + '">' + (KIND_LABEL[e.k] || e.k) + '</span>' +
          '<span class="as-name">' + highlight(r.item.name, query) + '</span>' + overloads +
          (r.item.scope ? '<span class="as-scope">' + escapeHtml(r.item.scope) + '</span>' : '') + '</div>' + brief + '</a>';
      }).join('');
      panel.hidden = false;
    }

    function setActive(i) {
      var nodes = panel.querySelectorAll('.as-item');
      if (!nodes.length) { return; }
      active = (i + nodes.length) % nodes.length;
      nodes.forEach(function (n, j) { n.classList.toggle('as-active', j === active); });
      nodes[active].scrollIntoView({ block: 'nearest' });
    }

    field.addEventListener('input', function () { render(field.value); });
    field.addEventListener('focus', function () { if (field.value.trim()) { render(field.value); } });
    field.addEventListener('keydown', function (ev) {
      if (ev.key === 'ArrowDown') { ev.preventDefault(); setActive(active + 1); }
      else if (ev.key === 'ArrowUp') { ev.preventDefault(); setActive(active - 1); }
      else if (ev.key === 'Enter' && active >= 0 && results[active]) {
        window.location.href = results[active].item.e.u;
      } else if (ev.key === 'Escape') { panel.hidden = true; field.blur(); }
    });
    document.addEventListener('click', function (ev) {
      if (!box.contains(ev.target)) { panel.hidden = true; }
    });
    // "/" focuses the search box, as on most documentation sites.
    document.addEventListener('keydown', function (ev) {
      if (ev.key === '/' && !/^(INPUT|TEXTAREA)$/.test(document.activeElement.tagName)) {
        ev.preventDefault();
        field.focus();
        field.select();
      }
    });
  }

  if (typeof window.__articulusSearchForTest === 'undefined') {
    if (document.readyState === 'loading') { document.addEventListener('DOMContentLoaded', function () { setTimeout(init, 0); }); }
    else { setTimeout(init, 0); }
  }
  window.__articulusSearch = { prepare: prepare, search: search };
})();
