// Use a typographic minus for displayed numbers. Keep select values machine-readable.
function displayNumbers(text) {
  return String(text).replace(/(^|[\s[(,=]|\de)-(?=\d)/gi, '$1−');
}

// A masked diagram must not offer a link to the unmasked SVG. Restore the
// original figure for print and when the reader uncovers the evidence.
function clue(id, crop, description) {
  const image = document.querySelector('img[src="assets/' + id + '.svg"]');
  if (!image) return () => {};
  const link = image.closest('a.art');
  const href = link.getAttribute('href');
  const caption = image.closest('figure')?.querySelector('figcaption');
  const alt = image.alt;
  const print = matchMedia('print');
  let covered = false;
  function display() {
    const mask = covered && !print.matches;
    image.style.clipPath = mask ? crop : '';
    image.alt = mask ? description : alt;
    link.removeAttribute('aria-label');
    if (mask) link.removeAttribute('href');
    else link.setAttribute('href', href);
    if (caption) caption.hidden = mask;
  }
  print.addEventListener('change', display);
  return mask => { covered = mask; display(); };
}

const revealControl = ['Show', ['Hidden', 'Reveal']];
function experiment(id, question, controls, calculate) {
  const image = document.querySelector('img[src="assets/' + id + '.svg"]');
  if (!image) return;
  const form = document.createElement('form');
  form.className = 'experiment';
  const title = document.createElement('strong');
  title.id = 'question-' + id;
  form.setAttribute('aria-labelledby', title.id);
  if (Array.isArray(question)) title.append(...question);
  else title.textContent = question;
  form.append(title);
  const inputs = controls.map(([name, choices, initial = choices[0]], index) => {
    const label = document.createElement('label');
    label.append(name + ' ');
    const input = document.createElement('select');
    input.id = 'control-' + id + '-' + index;
    for (const choice of choices) {
      const selected = choice === initial;
      input.add(new Option(displayNumbers(choice), choice, selected, selected));
    }
    label.append(input);
    form.append(label);
    return input;
  });
  const result = document.createElement('output');
  result.setAttribute('for', inputs.map(input => input.id).join(' '));
  const reset = document.createElement('button');
  reset.type = 'reset';
  reset.textContent = 'Reset';
  form.append(reset, result);
  form.dataset.figure = id;
  (image.closest('figure') || image.closest('.art')).after(form);
  const update = () => { result.textContent = displayNumbers(calculate(...inputs.map(input => input.value))); };
  form.onchange = update;
  form.onreset = () => requestAnimationFrame(update);
  update();
  return form;
}

const rows = [...document.querySelectorAll('tr[data-lane]')];
if (rows.length) {
  const names = rows.map(row => row.querySelector('th').firstChild.textContent);
  const form = experiment('01-1', 'Which milestones share a marker?', [['Milestone', names]], name => {
    const chosen = rows[names.indexOf(name)];
    for (const row of rows) row.classList.toggle('related', row.dataset.lane === chosen.dataset.lane);
    return rows.filter(row => row.classList.contains('related')).map(row => names[rows.indexOf(row)]).join(' · ');
  });
  form.id = 'milestones';
  const jump = document.createElement('a');
  jump.textContent = 'Find in table';
  jump.href = '#chosen-event';
  const back = document.createElement('a');
  back.textContent = 'Back to milestones';
  back.href = '#milestones';
  function markRow() {
    const row = rows[form.querySelector('select').selectedIndex];
    for (const item of rows) item.removeAttribute('id');
    if (back.previousSibling?.nodeType === Node.TEXT_NODE && back.previousSibling.data === ' ') back.previousSibling.remove();
    row.id = 'chosen-event';
    row.lastElementChild.append(' ', back);
  }
  form.append(jump);
  form.addEventListener('change', markRow);
  form.addEventListener('reset', () => requestAnimationFrame(markRow));
  markRow();
}

for (const id of ['03-2', '06-1']) {
  const helpers = id === '06-1';
  const question = helpers
    ? 'Which line separates the cases? Each helper subtracts one bit from the other and clips negative results to zero.'
    : 'Which line separates the four inputs?';
  const form = experiment(id, question,
    [...(helpers ? [['Coordinates', ['Inputs', 'Helper outputs (Chapter 6)']]] : []),
     ['Rule', ['XOR', 'AND']],
     ['Weight on first coordinate', [-1, 0, 1], 1], ['Weight on second coordinate', [-1, 0, 1], 1],
     ['Cutoff', [-1.5, -0.5, 0.5, 1.5], 0.5], revealControl],
    (...values) => {
      const mode = helpers ? values.shift() : 'Inputs';
      const [rule, first, second, cutoff, show] = values;
      const points = [[0,0],[0,1],[1,0],[1,1]].map(([x,y]) => {
        const [a,b] = mode === 'Inputs' ? [x,y] : [Math.max(0,x-y), Math.max(0,y-x)];
        const expected = rule === 'XOR' ? x !== y : Boolean(x && y);
        const alarm = a*first + b*second > Number(cutoff);
        return {x,y,a,b,expected,alarm};
      });
      const plot = document.querySelector('[data-figure="'+id+'"] .boundary');
      if (plot) {
        // Plot the decision boundary over the same two axes in both views.
        let line = '';
        const x = p => 50+120*p, y = p => 170-120*p;
        if (+second) {
          const height = a => y((cutoff-first*a)/second);
          line = 'M0 '+height(-50/120)+' L220 '+height(170/120);
        } else if (+first) line = 'M'+x(cutoff/first)+' 0v220';
        plot.innerHTML = '<path d="M50 15V170H207" fill="none" stroke="#182C3D"/>'+
          '<path stroke="#AB431D" stroke-width="2" d="'+line+'"/>'+
          points.map(({x:i,y:j,a,b,expected}) => {
            const offset = mode !== 'Inputs' && i===1 && j===1 ? 28 : -15;
            return '<g transform="translate('+x(a)+' '+y(b)+')"><circle r="7" stroke="#182C3D" fill="'+
              (expected ? '#2DD4BF' : 'white')+'"/><text text-anchor="middle" y="'+offset+'">'+i+j+(expected?' +':' −')+'</text></g>';
          }).join('');
      }
      if (show === 'Hidden') return 'Predict which inputs raise the alarm, then choose Reveal.';
      const errors = points.filter(p => p.alarm !== p.expected).length;
      const note = mode === 'Inputs' && rule === 'XOR' ?
        '\nBoth diagonals have midpoint (0.5, 0.5). A line separating their endpoints would put that midpoint on both sides.' :
        mode !== 'Inputs' ? '\n00 and 11 now share a location. Can you still distinguish them?' : '';
      return points.map(p => '('+p.x+', '+p.y+') → ('+p.a+', '+p.b+')   '+(p.alarm?'alarm':'quiet')+
        (p.alarm===p.expected?' ✓':' — wrong')).join('\n')+'\nMistakes: '+errors+' of 4.'+note;
    });
  if (form) {
    const svg = document.createElementNS('http://www.w3.org/2000/svg','svg');
    svg.setAttribute('viewBox','0 0 220 220');
    svg.setAttribute('class','boundary');
    svg.setAttribute('aria-hidden','true');
    form.querySelector('output').before(svg);
    form.onchange();
  }
}
const recording = document.createElement('code');
recording.textContent = 'lab9';
experiment('19-3', ['How many position pairs does a layer score for the ', recording,
  ' recording? Change the video grouping or audio hop and compare with 180 positions and 32,400 pairs.'],
  [['Frames per group', [1,2,4,8]], ['Audio hop in samples', [160,320], 320], ['Frame order', ['Original','Swap first two']]],
  (frames, hop, order) => {
    const audio = Math.floor((16000-320)/hop)+1;
    const video = 128/frames;
    const total = 2+audio+video;
    const patch = order === 'Original' ? [255,0] : [0,255];
    return '2 text + '+audio+' audio + '+video+' video = '+total+' positions, '+total**2+
      ' pairs.\nFirst pixel in two frames: '+patch.join(', ')+'. Their average is always 127.5.';
  });
experiment('30-1', 'When does the flash appear to come first?',
  [['Microphone delay (s)', [0,0.5,0.6,0.7,1]], ['Shift both clocks (s)', [0,10]]],
  (delay, shift) => {
    const click = 2 + Math.round(delay*10) + shift*10;
    const flash = 8 + shift*10;
    return 'Click '+click/10+' s, flash '+flash/10+' s. '+(click===flash ? 'Tie.' : click<flash ? 'Click first.' : 'Flash first.');
  });
experiment('32-1', 'Would one more attempt help the verifier?',
  [['Attempts', Array.from({length:64},(_,i)=>i+1)], ['Persuasive errors (%)', [0,1,2,5,10], 2]],
  (n, rate) => {
    const bad = rate/100;
    const selected = k => (1-bad)**k - (0.65-bad)**k;
    const percent = p => (100*p).toFixed(1)+'%';
    let best = 1;
    for (let k=2;k<=64;k++) if (selected(k)>selected(best)) best=k;
    return 'At least one correct: '+percent(1-.65**n)+'. Selected correctly: '+percent(selected(n))+
      '. Best of 1–64: '+best+' attempts ('+percent(selected(best))+').';
  });
