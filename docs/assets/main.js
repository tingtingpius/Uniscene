const config = window.CONFIG;

// Unreleased resources remain disabled.
function resourceLink(key, label, className = 'resource') {
  const url = config[key];
  const internal = typeof url === 'string' && /^#[a-z][a-z0-9-]*$/i.test(url);
  const enabled = internal || (typeof url === 'string' && /^https:\/\/[^\s]+$/.test(url));
  const element = document.createElement(enabled ? 'a' : 'button');
  element.className = className;
  element.textContent = label;
  if (enabled) {
    element.href = url;
    if (!internal) {
      element.target = '_blank';
      element.rel = 'noopener noreferrer';
    }
  } else {
    element.type = 'button';
    element.disabled = true;
    element.title = `${label} will be available after release`;
  }
  return element;
}

document.querySelectorAll('[data-resource]').forEach(slot => {
  slot.replaceWith(resourceLink(slot.dataset.resource, slot.textContent, slot.className));
});
const identity = document.querySelector('#identity');
identity.textContent = [config.AUTHOR_LIST, config.AFFILIATIONS].filter(Boolean).join(' · ');
identity.hidden = !identity.textContent;
if (config.CONTACT_EMAIL && /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(config.CONTACT_EMAIL)) {
  const contact = document.querySelector('#contact');
  contact.href = `mailto:${config.CONTACT_EMAIL}`;
  contact.textContent = 'Contact';
  contact.hidden = false;
}

const menu = document.querySelector('#menu-toggle');
const nav = document.querySelector('#navigation');
menu.addEventListener('click', () => {
  const expanded = menu.getAttribute('aria-expanded') !== 'true';
  menu.setAttribute('aria-expanded', String(expanded));
  nav.classList.toggle('open', expanded);
});
nav.querySelectorAll('a').forEach(a => a.addEventListener('click', () => {
  nav.classList.remove('open');
  menu.setAttribute('aria-expanded', 'false');
}));

document.querySelectorAll('[role="tablist"]').forEach(list => {
  const tabs = [...list.querySelectorAll('[role="tab"]')];
  function activate(tab) {
    tabs.forEach(item => {
      const active = item === tab;
      item.setAttribute('aria-selected', String(active));
      item.tabIndex = active ? 0 : -1;
      document.getElementById(item.getAttribute('aria-controls')).hidden = !active;
    });
  }
  tabs.forEach((tab, index) => {
    tab.addEventListener('click', () => activate(tab));
    tab.addEventListener('keydown', event => {
      const changes = { ArrowLeft: (index + tabs.length - 1) % tabs.length, ArrowRight: (index + 1) % tabs.length, Home: 0, End: tabs.length - 1 };
      if (!(event.key in changes)) return;
      event.preventDefault();
      const next = tabs[changes[event.key]];
      activate(next);
      next.focus();
    });
  });
});

// Compute ranks from each table's raw numbers. Ties share the same rank.
document.querySelectorAll('table').forEach(table => {
  const headers = [...table.querySelectorAll('thead tr:last-child th')];
  headers.forEach((header, column) => {
    if (!header.dataset.direction) return;
    const cells = [...table.tBodies[0].rows].map(row => row.cells[column]);
    const values = [...new Set(cells.filter(cell => cell.dataset.value).map(cell => Number(cell.dataset.value)))];
    values.sort((a, b) => header.dataset.direction === 'min' ? a - b : b - a);
    cells.forEach(cell => {
      if (!cell.dataset.value) return;
      const rank = values.indexOf(Number(cell.dataset.value)) + 1;
      if (rank <= 3) cell.classList.add(`rank-${rank}`);
    });
  });
});

const dialog = document.querySelector('#lightbox');
const image = document.querySelector('#lightbox-image');
const label = document.querySelector('#lightbox-label');
let activeImages = [];
let activeIndex = 0;
function showImage(index) {
  activeIndex = (index + activeImages.length) % activeImages.length;
  const selected = activeImages[activeIndex];
  image.src = selected.querySelector('img').src;
  image.alt = selected.querySelector('img').alt;
  label.textContent = image.alt;
  document.querySelector('#lightbox-position').textContent = `${activeIndex + 1} / ${activeImages.length}`;
}
document.querySelectorAll('.gallery-item').forEach(button => {
  button.addEventListener('click', () => {
    activeImages = [...button.closest('[role="tabpanel"]').querySelectorAll('.gallery-item')];
    showImage(activeImages.indexOf(button));
    dialog.showModal();
  });
});
document.querySelector('#lightbox-close').addEventListener('click', () => dialog.close());
document.querySelector('#lightbox-prev').addEventListener('click', () => showImage(activeIndex - 1));
document.querySelector('#lightbox-next').addEventListener('click', () => showImage(activeIndex + 1));
dialog.addEventListener('keydown', event => {
  if (event.key === 'ArrowLeft') { event.preventDefault(); showImage(activeIndex - 1); }
  if (event.key === 'ArrowRight') { event.preventDefault(); showImage(activeIndex + 1); }
});
dialog.addEventListener('click', event => { if (event.target === dialog) dialog.close(); });

document.querySelectorAll('img').forEach(img => {
  img.addEventListener('error', () => {
    const replacement = document.createElement('div');
    replacement.className = 'missing-media';
    replacement.textContent = img.alt || 'Research visual coming soon';
    replacement.setAttribute('role', 'img');
    replacement.setAttribute('aria-label', replacement.textContent);
    img.replaceWith(replacement);
  }, { once: true });
});

const bibtex = config.BIBTEX || '';
document.querySelector('#bibtex').textContent = bibtex;
document.querySelector('#copy-bibtex').disabled = !bibtex.trim();
document.querySelector('#copy-bibtex').addEventListener('click', async () => {
  const status = document.querySelector('#copy-feedback');
  try {
    if (!navigator.clipboard) throw new Error('Clipboard unavailable');
    await navigator.clipboard.writeText(bibtex);
    status.textContent = 'BibTeX copied.';
  } catch {
    const selection = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(document.querySelector('#bibtex'));
    selection.removeAllRanges();
    selection.addRange(range);
    status.textContent = 'BibTeX selected. Press Ctrl+C (or ⌘C) to copy.';
  }
});

if (!matchMedia('(prefers-reduced-motion: reduce)').matches && 'IntersectionObserver' in window) {
  const observer = new IntersectionObserver(entries => {
    entries.forEach(entry => { if (entry.isIntersecting) { entry.target.classList.add('visible'); observer.unobserve(entry.target); } });
  }, { threshold: 0.05 });
  document.querySelectorAll('.reveal').forEach(section => observer.observe(section));
  document.documentElement.classList.add('motion-enabled');
}
