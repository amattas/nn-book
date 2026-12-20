const sidebar = document.querySelector('#sidebar');
const toggle = document.querySelector('[aria-controls="sidebar"]');
const narrow = matchMedia('(max-width: 60rem)');
const prefix = 'reader:' + new URL('.', location.href).pathname + ':';
function preference(name, fallback) {
  try { return JSON.parse(localStorage.getItem(prefix + name)) ?? fallback; }
  catch { return fallback; }
}
function remember(name, value) {
  try { localStorage.setItem(prefix + name, JSON.stringify(value)); }
  catch { /* Storage is optional in downloaded copies. */ }
}
const closeButton = document.createElement('button');
closeButton.textContent = 'Close contents';
sidebar.prepend(closeButton);
const mode = () => narrow.matches ? 'phone' : 'desktop';
function display(open, focus = false) {
  const drawer = open && narrow.matches;
  sidebar.hidden = !open;
  toggle.setAttribute('aria-expanded', String(open));
  document.body.classList.toggle('drawer', drawer);
  closeButton.hidden = !drawer;
  for (const el of document.querySelectorAll('main,header,footer,.skip')) el.inert = drawer;
  if (drawer) closeButton.focus();
  else if (focus) toggle.focus();
}
function choose(open) {
  remember(mode(), open);
  display(open, !open);
}
toggle.hidden = false;
toggle.onclick = () => choose(sidebar.hidden);
closeButton.onclick = () => choose(false);
document.addEventListener('keydown', e => {
  if (!e.defaultPrevented && e.key === 'Escape' && narrow.matches && !sidebar.hidden) choose(false);
});
document.addEventListener('click', e => {
  if (narrow.matches && !sidebar.hidden && !sidebar.contains(e.target) && e.target !== toggle) choose(false);
});
sidebar.addEventListener('click', e => {
  if (narrow.matches && e.target.closest('a')) {
    remember(mode(), false);
    display(false);
  }
});
for (const part of sidebar.querySelectorAll('details')) {
  part.open = preference(part.dataset.part, part.open);
  part.ontoggle = () => remember(part.dataset.part, part.open);
}
const restore = () => display(preference(mode(), !narrow.matches));
restore();
narrow.addEventListener('change', restore);

const sections = [...sidebar.querySelectorAll('.section')];
const targets = sections.map(link => document.getElementById(link.hash.slice(1)));
function highlight() {
  const index = targets.findLastIndex(node => node.getBoundingClientRect().top <= innerHeight * .3);
  sections.forEach((link,i) => link.classList.toggle('active', index === i));
}
const observer = new IntersectionObserver(highlight, {rootMargin:'0px 0px -70% 0px'});
targets.forEach(node => observer.observe(node));
const resize = new ResizeObserver(entries => {
  for (const {target} of entries) {
    if (target.scrollWidth > target.clientWidth + 1) target.tabIndex = 0;
    else target.removeAttribute('tabindex');
  }
});
document.querySelectorAll('.scroll').forEach(node => resize.observe(node));
