(function () {
  function init() {
    if (document.getElementById('pr-backtotop')) return;

    var btn = document.createElement('button');
    btn.id = 'pr-backtotop';
    btn.type = 'button';
    btn.setAttribute('aria-label', '回到顶部');
    btn.title = '回到顶部';
    btn.textContent = '↑';
    btn.style.cssText = [
      'position:fixed',
      'right:18px',
      'bottom:18px',
      'width:40px',
      'height:40px',
      'padding:0',
      'border:1px solid #e4dfd3',
      'border-radius:50%',
      'background:#fff',
      'color:#3f4147',
      'font:600 18px/1 system-ui,sans-serif',
      'display:flex',
      'align-items:center',
      'justify-content:center',
      'cursor:pointer',
      'box-shadow:0 1px 2px rgba(27,28,31,.05),0 8px 24px rgba(27,28,31,.08)',
      'z-index:60',
      'opacity:0',
      'pointer-events:none',
      'transition:opacity .2s,color .2s,border-color .2s'
    ].join(';');

    btn.addEventListener('click', function () {
      var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      window.scrollTo({ top: 0, behavior: reduce ? 'auto' : 'smooth' });
    });
    btn.addEventListener('mouseenter', function () {
      btn.style.color = '#b45309';
      btn.style.borderColor = '#b45309';
    });
    btn.addEventListener('mouseleave', function () {
      btn.style.color = '#3f4147';
      btn.style.borderColor = '#e4dfd3';
    });
    document.body.appendChild(btn);

    function update() {
      if (window.scrollY > 400) {
        btn.style.opacity = '1';
        btn.style.pointerEvents = 'auto';
      } else {
        btn.style.opacity = '0';
        btn.style.pointerEvents = 'none';
      }
    }
    window.addEventListener('scroll', update, { passive: true });
    update();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
