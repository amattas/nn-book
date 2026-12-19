// A downloaded copy has no parent version index and needs no network access.
if (location.protocol !== 'file:') {
  const parts = location.pathname.split('/');
  const current = parts.at(-2);
  if (/^(dev|latest|\d+\.\d+(?:\.\d+)?)$/.test(current)) {
    fetch('../versions.json').then(response => response.json()).then(versions => {
      const label = document.createElement('label');
      label.textContent = 'Version ';
      const select = document.createElement('select');
      const entries = versions.filter(v => v.version !== 'dev');
      entries.sort((a,b) => b.version.localeCompare(a.version,'en',{numeric:true}));
      if (entries.some(v => v.aliases.includes('latest'))) {
        entries.unshift({version:'latest', title:'Latest stable'});
      }
      entries.push({version:'dev', title:'Development'});
      for (const {version, title, aliases} of entries) {
        const active = version === current || (current !== 'latest' && aliases?.includes(current));
        select.add(new Option(title, version, false, active));
      }
      const go = document.createElement('button');
      go.textContent = 'Go';
      go.onclick = () => {
        location.href = '../' + encodeURIComponent(select.value) + '/' +
          (parts.at(-1) || 'index.html') + location.hash;
      };
      label.append(select);
      const switcher = document.createElement('span');
      switcher.append(label,go);
      document.querySelector('header nav').append(switcher);
    }).catch(() => { /* Keep standalone reading and downloads usable. */ });
  }
}
