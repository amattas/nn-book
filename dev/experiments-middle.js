// These small examples use the same values as the chapter diagrams.
(() => {
  experiment('11-1', 'Where do the two slopes go at a learning rate of 0.1?',
    [['History', ['the cat', 'the the']]], history => {
      const repeated = history === 'the the';
      return repeated
        ? 'the: −1 + 0.4 = −0.6 → add 0.06. The cat row stays put.'
        : 'the: −1 → add 0.10. cat: 0.4 → subtract 0.04.';
    });

  experiment('12-1', 'Can the average tell you which sensor ran hot?',
    [['Readings', ['20, 22', '22, 20', '21, 21']]], readings => {
      const pair = readings.split(', ').map(Number);
      const code = (pair[0] + pair[1]) / 2;
      const error = pair.reduce((sum, x) => sum + (x - code) ** 2, 0);
      return readings + ' → code ' + code + ' → ' + code + ', ' + code +
        '. Total squared error: ' + error + '. All three pairs share this code.';
    });

  // Replay the same random matrices at each scale. Start with unit power.
  function randomStream(seed) {
    let state = seed;
    return () => {
      state = (Math.imul(1664525, state) + 1013904223) >>> 0;
      return (state + 0.5) / 4294967296;
    };
  }
  function normal(random) {
    return Math.sqrt(-2 * Math.log(random())) * Math.cos(2 * Math.PI * random());
  }
  experiment('13-1', 'How fast does the average square change after each ReLU?',
    [['Weight variance', ['1/64', '2/64', '3/64']], ['Layers', [1, 5, 10, 15, 20]]],
    (variance, depth) => {
      const random = randomStream(123);
      const gain = parseInt(variance, 10);
      const scale = Math.sqrt(gain / 64);
      let x = Array(64).fill(1);
      for (let layer = 0; layer < Number(depth); layer++) {
        x = x.map(() => Math.max(0, x.reduce((sum, value) => sum + scale * normal(random) * value, 0)));
      }
      const power = x.reduce((sum, value) => sum + value * value, 0) / 64;
      return 'Expected power: ' + ((gain / 2) ** depth).toPrecision(4) +
        '. One input, 64 units, browser seed 123: ' + power.toPrecision(4) + '.';
    });

  experiment('13-2', 'Which path carries a score of 80 and a slope of 1?',
    [['Constant correction', [3, 0]], ['Shortcut', ['Connected', 'Disconnected']]],
    (correction, shortcut) => {
      const linked = shortcut === 'Connected';
      return 'Output: ' + (linked ? '80' : '0') + ' + ' + correction + ' = ' +
        ((linked ? 80 : 0) + Number(correction)) + '. Slope back to the input: ' +
        (linked ? 1 : 0) + '. A constant correction has zero slope.';
    });

  experiment('14-1', 'Which digit sent this point? Guess before revealing the source.',
    [['Centers', ['−2 and 2', '−0.5 and 0.5', 'Both 0']], ['Draw', [1, 2, 3, 4, 5, 6]],
      ['Guess', ['Undecided', '3', '8']], ['Source', ['Hide', 'Reveal']]],
    (centers, draw, guess, reveal) => {
      const random = randomStream(9173 + 1319 * draw);
      const digit = random() < 0.5 ? '3' : '8';
      const separation = {'−2 and 2': 2, '−0.5 and 0.5': 0.5, 'Both 0': 0}[centers];
      const point = (digit === '3' ? -separation : separation) + normal(random);
      const clue = 'One coordinate: ' + point.toFixed(2) + '. Both spreads are 1. The first center belongs to 3.';
      if (reveal === 'Hide') return clue + (guess === 'Undecided' ? '' : ' You chose ' + guess + '.');
      return clue + ' Source: ' + digit + '.' + (guess === 'Undecided' ? '' : guess === digit ? ' Correct.' : ' Miss.') +
        (separation === 0 ? ' Equal centers leave you guessing at chance.' : '');
    });

  const faces = document.querySelector('img[src="assets/15-1.svg"]');
  if (faces) {
    const fullAlt = faces.alt;
    const caption = faces.closest('figure')?.querySelector('figcaption');
    const print = window.matchMedia('print');
    let single = true;
    function showFaces() {
      const crop = single && !print.matches;
      faces.style.clipPath = crop ? 'inset(52% 70% 0 16%)' : '';
      faces.alt = crop ? 'One generated face with a smile and an orange shirt.' : fullAlt;
      if (caption) caption.hidden = crop;
    }
    print.addEventListener('change', showFaces);
    experiment('15-1', 'Would this face fit the training set? Then reveal the batch.',
      [['Judgment', ['Unsure', 'Yes', 'No']], ['Show', ['One face', 'Whole batch']]],
      (guess, view) => {
        single = view === 'One face';
        showFaces();
        return 'Your judgment: ' + guess + '. ' + (single ? 'What else would you want to see?' :
          'The generator repeats one face five times. A plausible face can hide missing variety.');
      });
  }

  experiment('15-2', 'Which weights change on this step?',
    [['Update', ['Discriminator', 'Generator']]], step => step === 'Discriminator'
      ? 'Update D. Treat generated images as fixed inputs. Stop at the image, leaving G unchanged.'
      : 'Update G. Pass the derivative through D to the generated image and back to G. Keep D frozen.');

  experiment('16-2', 'Which English word gets the most weight?',
    [['French output', ['maison', 'rouge', 'la']]], word => {
      const row = {la: [80, 10, 10], maison: [10, 15, 75], rouge: [5, 90, 5]}[word];
      const words = ['the', 'red', 'house'];
      return words.map((w, i) => w + ' ' + row[i] + '%').join(' + ') +
        ' = 100%. Strongest match: ' + words[row.indexOf(Math.max(...row))] + '.';
    });

  experiment('17-1', 'Can the order of two operations change the letter count?',
    [['Middle frame', ['Blank', 'A']], ['First operation', ['Merge repeats', 'Erase blanks']]],
    (middle, first) => {
      const input = middle === 'Blank' ? 'A–A' : 'AAA';
      const merge = path => path.replace(/A+/g, 'A');
      const erase = path => path.replace(/–/g, '');
      const a = first === 'Merge repeats' ? merge : erase;
      const b = a === merge ? erase : merge;
      return input + ' → ' + a(input) + ' → ' + b(a(input)) + '. CTC gives ' + erase(merge(input)) + '.';
    });

  experiment('17-2', 'How much probability reaches this cell?',
    [['Frame', [3, 2, 1]], ['Column', ['Writing A', 'After A', 'Before A']]],
    (frame, column) => {
      const cell = ['Before A', 'Writing A', 'After A'].indexOf(column);
      const probability = [0.6, 0.4, 0.6];
      let row = [1, 0, 0];
      let calculation;
      for (let i = 1; i <= 3; i++) {
        const next = row.map((mass, j) => (mass + (j ? row[j - 1] : 0)) * probability[j]);
        if (i === Number(frame)) {
          const terms = cell ? [row[cell - 1], row[cell]] : [row[0]];
          calculation = '(' + terms.map(x => x.toFixed(3)).join(' + ') + ') × ' +
            probability[cell] + ' = ' + next[cell].toFixed(3);
        }
        row = next;
      }
      return calculation + '. Final probability of A: ' + row[1].toFixed(3) + ' + ' +
        row[2].toFixed(3) + ' = ' + (row[1] + row[2]).toFixed(3) + '.';
    });

  experiment('18-1', 'How many embedding rows does lower need?',
    [['Merges applied', [0, 1, 2]]], count => {
      const ids = {l: 1, o: 2, w: 3, e: 5, r: 9, lo: 11, low: 12};
      const pieces = [...'lower'];
      for (let i = 0; i < Number(count); i++) pieces.splice(0, 2, pieces[0] + pieces[1]);
      return pieces.join(' · ') + ' → ' + pieces.length + ' pieces. Example IDs: ' +
        pieces.map(piece => ids[piece]).join(', ') + '.';
    });

  experiment('18-2', 'How much of the total weight comes from this path?',
    [['Pieces', ['ab', 'a + b']]], path => {
      const weight = path === 'ab' ? 0.2 : 0.4 * 0.4;
      return (path === 'ab' ? '0.20' : '0.40 × 0.40 = 0.16') + ' out of 0.36, or ' +
        (100 * weight / 0.36).toFixed(1) + '% of the weight for ab.';
    });

  experiment('19-1', 'Which starting values can reach node zero by this round?',
    [['Rounds', [0, 1, 2, 3, 4]]], rounds =>
      [0, 1, 2, 3, 4].map(node => node + (node <= rounds ? ' ✓' : ' ×')).join('   ') +
      '. ✓ can influence node zero. × still too far away.');

  experiment('19-2', 'Do self-loops matter if the center value is zero?',
    [['Self-loops', ['On', 'Off']]], loops => {
      const extra = loops === 'On' ? 1 : 0;
      const edge = 1 + extra, center = 2 + extra;
      return 'Degrees: ' + [edge, center, edge].join(', ') + '. Center: (1 + 2) / √' +
        edge * center + ' = ' + (3 / Math.sqrt(edge * center)).toFixed(3) +
        '. The center contributes zero, but its degree changes the other weights.';
    });

  experiment('20-1', 'Which words may the decoder consult?',
    [['Predict', ['la', 'maison', 'rouge']]], word => {
      const target = ['begin', 'la', 'maison', 'rouge'];
      return 'Source: the red house. Allowed target prefix: ' + target.slice(0, target.indexOf(word)).join(' ') +
        '. Next word: ' + word + '.';
    });

  experiment('20-2', 'Can changing the last word affect earlier outputs?',
    [['Mask', ['Causal', 'Off']], ['Last word', ['the (1)', 'a (5)']]], (mask, last) => {
      // Equal scores give a uniform average over all visible scalar values.
      function earlier(end) {
        const values = [0, 1, 3, 2, end];
        return values.slice(0, -1).map((_, i) => {
          const visible = mask === 'Causal' ? values.slice(0, i + 1) : values;
          return (visible.reduce((a, b) => a + b, 0) / visible.length).toFixed(2);
        }).join(', ');
      }
      const edited = last === 'a (5)';
      return 'Equal scores, values 0, 1, 3, 2, ' + (edited ? 5 : 1) +
        '. First four outputs with the: ' + earlier(1) + '. Selected: ' + earlier(edited ? 5 : 1) + '.';
    });
})();
