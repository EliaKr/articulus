// MathJax configuration for pymdownx.arithmatex (generic mode). The macros are those of
// docs/doxygen/formula_macros.tex, so formulas read the same in the guides and the C++ reference.
window.MathJax = {
  loader: {
    load: ["[tex]/boldsymbol"],
  },
  tex: {
    packages: { "[+]": ["boldsymbol"] },
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true,
    macros: {
      transpose: "{}^{\\mathsf T}",
      skewmat: ["[#1]_{\\times}", 1],
      twist: ["\\begin{bmatrix}#1\\\\#2\\end{bmatrix}", 2],
      norm: ["\\left\\lVert #1\\right\\rVert", 1],
      R: "\\mathbb{R}",
      SO: "\\mathrm{SO}",
      SE: "\\mathrm{SE}",
      Exp: "\\operatorname{Exp}",
    },
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex",
  },
};

// Re-typeset after instant navigation.
document$.subscribe(() => {
  MathJax.startup.output.clearCache();
  MathJax.typesetClear();
  MathJax.texReset();
  MathJax.typesetPromise();
});
