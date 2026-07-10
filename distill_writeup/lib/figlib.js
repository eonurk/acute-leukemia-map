// figlib — shared drawing layer for the interactive figure companions.
// Mirrors src/natfig.py so a widget and its static counterpart share one palette,
// one colormap and one set of typographic conventions.
window.FIG = (function(){
  const FONT = 'Arial, Helvetica, "DejaVu Sans", sans-serif';
  const INK = "#222222", MUTED = "#8A8A8A", GRID = "#E6E6E6";
  const METHOD = {InstaPrism:"#0072B2", NNLS:"#E69F00", MuSiC:"#009E73"};
  const LINEAGE = {"primitive":"#0072B2","myeloid":"#E69F00","ery/mega":"#D55E00",
                   "B":"#009E73","T/NK":"#CC79A7","thymic":"#B49FD8"};
  const TIER = {"AML entity":"#0072B2","MDR mutation":"#D55E00","MDS cytogenetics":"#009E73",
                "B-ALL subtype":"#CC79A7","T-ALL subtype":"#7D5BA6"};
  // NF.SEQ / NF.DIVERGING, sampled the way matplotlib interpolates its stops
  const SEQ = [[247,251,253],[215,233,242],[147,196,222],[61,143,192],[27,94,150],[11,51,85]];
  const DIV = [[0,114,178],[143,184,212],[239,239,239],[235,178,122],[213,94,0]];

  function ramp(stops, t){
    t = Math.max(0, Math.min(1, t)) * (stops.length - 1);
    const i = Math.min(Math.floor(t), stops.length - 2), f = t - i, a = stops[i], b = stops[i+1];
    return "rgb(" + a.map((v,k)=>Math.round(v + (b[k]-v)*f)).join(",") + ")";
  }
  const seq = t => ramp(SEQ, t);
  const div = t => ramp(DIV, (t + 1) / 2);   // t in [-1,1]

  // Size a canvas to its container at device resolution and return a CSS-pixel context.
  // `minW` holds a floor on the drawing width; below it the container should scroll
  // rather than let a multi-column layout collapse into itself.
  function fit(canvas, height, minW = 0){
    const w = Math.max(canvas.parentNode.clientWidth, minW), dpr = window.devicePixelRatio || 1;
    canvas.width = w * dpr; canvas.height = height * dpr;
    canvas.style.width = w + "px"; canvas.style.height = height + "px";
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, height);
    return {ctx, w, h: height};
  }
  // Every canvas label is authored at its matplotlib point size and scaled here, so the
  // figures keep one typographic ratio. Call sites that hardcode a matching pixel offset
  // (line heights, label gutters) must scale it by TSCALE too.
  const TSCALE = 1.25;
  function text(ctx, s, x, y, {size=8, color=INK, align="left", base="middle", rot=0, bold=false}={}){
    ctx.save(); ctx.translate(x, y); if(rot) ctx.rotate(rot * Math.PI/180);
    ctx.font = (bold?"bold ":"") + (size * TSCALE) + "px " + FONT;
    ctx.fillStyle = color; ctx.textAlign = align; ctx.textBaseline = base;
    ctx.fillText(s, 0, 0); ctx.restore();
  }
  function marker(ctx, kind, x, y, r, fill){
    ctx.beginPath();
    if(kind === "o") ctx.arc(x, y, r, 0, 2*Math.PI);
    else if(kind === "s") ctx.rect(x-r, y-r, 2*r, 2*r);
    else if(kind === "^"){ ctx.moveTo(x, y-r); ctx.lineTo(x+r, y+r); ctx.lineTo(x-r, y+r); ctx.closePath(); }
    else if(kind === "D"){ ctx.moveTo(x, y-r); ctx.lineTo(x+r, y); ctx.lineTo(x, y+r); ctx.lineTo(x-r, y); ctx.closePath(); }
    else { ctx.moveTo(x-r,y-r/2.6); ctx.lineTo(x-r/2.6,y-r/2.6); ctx.lineTo(x-r/2.6,y-r); ctx.lineTo(x+r/2.6,y-r);
           ctx.lineTo(x+r/2.6,y-r/2.6); ctx.lineTo(x+r,y-r/2.6); ctx.lineTo(x+r,y+r/2.6); ctx.lineTo(x+r/2.6,y+r/2.6);
           ctx.lineTo(x+r/2.6,y+r); ctx.lineTo(x-r/2.6,y+r); ctx.lineTo(x-r/2.6,y+r/2.6); ctx.lineTo(x-r,y+r/2.6); ctx.closePath(); }
    ctx.fillStyle = fill; ctx.fill();
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 0.5; ctx.stroke();
  }
  function vcolorbar(ctx, x, y, h, {stops=SEQ, hi="", lo="0", label=""}={}){
    for(let k=0;k<h;k++){ ctx.fillStyle = ramp(stops, 1-k/h); ctx.fillRect(x, y+k, 10, 1); }
    ctx.strokeStyle = INK; ctx.lineWidth = 0.5; ctx.strokeRect(x, y, 10, h);
    text(ctx, hi, x+13, y+3, {color:MUTED}); text(ctx, lo, x+13, y+h-3, {color:MUTED});
    if(label) text(ctx, label, x+42, y+h/2, {color:MUTED, align:"center", rot:90});
  }
  // Horizontal colorbar, for panels that sit side by side and cannot spare a right margin.
  function hcolorbar(ctx, x, y, w, {stops=SEQ, lo="0", hi="", label=""}={}){
    for(let k=0;k<w;k++){ ctx.fillStyle = ramp(stops, k/w); ctx.fillRect(x+k, y, 1, 8); }
    ctx.strokeStyle = INK; ctx.lineWidth = 0.5; ctx.strokeRect(x, y, w, 8);
    text(ctx, lo, x, y+16, {color:MUTED, align:"left"});
    text(ctx, hi, x+w, y+16, {color:MUTED, align:"right"});
    if(label) text(ctx, label, x+w/2, y+16, {color:MUTED, align:"center"});
  }
  // Tooltip bound to a canvas; `hit(x,y)` returns a string or null.
  function tooltip(canvas, tip, hit){
    canvas.addEventListener("mousemove", e => {
      const r = canvas.getBoundingClientRect();
      const s = hit(e.clientX - r.left, e.clientY - r.top);
      if(!s){ tip.style.opacity = 0; return; }
      tip.style.opacity = 1; tip.style.left = (e.clientX - r.left) + "px";
      tip.style.top = (e.clientY - r.top) + "px"; tip.innerHTML = s;
    });
    canvas.addEventListener("mouseleave", () => { tip.style.opacity = 0; });
  }
  // Redraw on resize, debounced.
  function responsive(fn){
    let t; window.addEventListener("resize", () => { clearTimeout(t); t = setTimeout(fn, 120); });
  }
  // Redraw whenever a container is resized, including the first time it is laid out.
  // Distill upgrades <d-figure> after this script runs, so the width at first draw can
  // still be 0; `load` catches that even where ResizeObserver is throttled with paint.
  function observe(el, fn){
    responsive(fn);
    window.addEventListener("load", fn);
    if(window.ResizeObserver){
      let w = -1;
      new ResizeObserver(() => { if(el.clientWidth !== w && el.clientWidth > 0){ w = el.clientWidth; fn(); } })
        .observe(el);
    }
  }
  const pearson = (a, b) => {
    const n = a.length, ma = a.reduce((s,v)=>s+v,0)/n, mb = b.reduce((s,v)=>s+v,0)/n;
    let sab=0, sa=0, sb=0;
    for(let i=0;i<n;i++){ const da=a[i]-ma, db=b[i]-mb; sab+=da*db; sa+=da*da; sb+=db*db; }
    return (sa>0 && sb>0) ? sab/Math.sqrt(sa*sb) : NaN;
  };
  return {FONT, INK, MUTED, GRID, METHOD, LINEAGE, TIER, SEQ, DIV, TSCALE,
          seq, div, ramp, fit, text, marker, vcolorbar, hcolorbar, tooltip, responsive, observe, pearson};
})();
