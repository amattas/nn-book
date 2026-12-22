// These small examples use the same values as the chapter diagrams.
(() => {
  const fixed = (x, digits = 2) => Number(x).toFixed(digits);

  experiment('11-1', 'Where do the two slopes go at a learning rate of 0.1?',
    [['History', ['the cat', 'the the']]], history => {
      const repeated = history === 'the the';
      return repeated
        ? 'the: (−0.225, 0) + (0, 0.225) = (−0.225, 0.225) → add (0.02, −0.02). The cat row stays put.'
        : 'the: (−0.615, 0) → add (0.06, 0). cat: (0, 0.615) → subtract (0, 0.06).';
    });

  experiment('12-1', 'Can the average tell you which sensor ran hot?',
    [['Readings', ['20, 22', '22, 20', '21, 21']], revealControl], (readings, show) => {
      if (show === 'Hidden') return 'Predict both reconstructed readings, then choose Reveal.';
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
    [['Constant correction', [0, 3], 3], ['Shortcut', ['Connected', 'Disconnected']], revealControl],
    (correction, shortcut, show) => {
      if (show === 'Hidden') return 'Predict the output and the slope back to the input, then choose Reveal.';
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
      const point = (digit === '3' ? separation : -separation) + normal(random);
      const clue = 'One coordinate: ' + point.toFixed(2) + '. Both spreads are 1. ' +
        (separation ? 'The positive center belongs to 3.' : 'Both digits have center 0.');
      if (reveal === 'Hide') return clue + (guess === 'Undecided' ? '' : ' You chose ' + guess + '.');
      return clue + ' Source: ' + digit + '.' + (guess === 'Undecided' ? '' : guess === digit ? ' Correct.' : ' Miss.') +
        (separation === 0 ? ' Equal centers leave you guessing at chance.' : '');
    });

  const showFaces = clue('15-1', 'inset(52% 70% 0 16%)',
    'One generated face with a smile and a yellow shirt.');
  experiment('15-1', 'Would this face fit the training set? Then reveal the batch.',
    [['Judgment', ['Unsure', 'Yes', 'No']], ['Show', ['One face', 'Whole batch']]],
    (guess, view) => {
      const single = view === 'One face';
      showFaces(single);
      return 'Your judgment: ' + guess + '. ' + (single ? 'What else would you want to see?' :
        'The generator repeats one face five times. A plausible face can hide missing variety.');
    });

  experiment('15-2', 'Which weights change on this step?',
    [['Update', ['Discriminator', 'Generator']]], step => step === 'Discriminator'
      ? 'Update D. Treat generated images as fixed inputs. Stop at the image, leaving G unchanged.'
      : 'Update G. Pass the derivative through D to the generated image and back to G. Keep D frozen.');

  // Use one reproducible noise field so the level is the only thing that changes.
  const house = document.createElement('canvas');
  house.width = house.height = 210;
  house.style.cssText = 'display:block;max-width:100%;height:auto;margin:.75rem auto';
  house.setAttribute('role', 'img');
  const doorway = experiment('16-1', 'When does the doorway disappear on this fixed noise pattern?',
    [['Noise (%)', [0, 20, 40, 60, 80, 100]]], percent => {
      const signal = 1 - percent / 100;
      const ctx = house.getContext('2d');
      let seed = 1409;
      let contrast = 0;
      for (let y = 0; y < 14; y++) {
        for (let x = 0; x < 14; x++) {
          seed = (1664525 * seed + 1013904223) >>> 0;
          const wall = (y < 6 && y > 0 && x > 2 && x < 11) || (y >= 6 && Math.abs(x - 6.5) < 12 - y);
          const door = x >= 6 && x <= 7 && y <= 4;
          const noise = (seed / 4294967296 - 0.5) * 1.2;
          const tone = Math.min(1, Math.max(0, 0.5 + signal * (wall && !door ? -0.4 : 0.4) + (1 - signal) * noise));
          const rgb = [255, 194, 51].map((sun, i) => Math.round(sun + tone * ([16, 39, 60][i] - sun)));
          ctx.fillStyle = 'rgb(' + rgb.join(',') + ')';
          ctx.fillRect(15 * x, 15 * (13 - y), 15, 15);
          if (y >= 1 && y <= 4 && x >= 5 && x <= 8) contrast += (door ? 1 : -1) * tone / 8;
        }
      }
      const summary = 'Mean door darkness minus adjacent wall darkness is ' + fixed(contrast) + ' on a 0–1 scale.';
      house.setAttribute('aria-label', displayNumbers(percent + '% noise on a house. ' + summary));
      return summary;
    });
  if (doorway) doorway.append(house);

  experiment('16-3', 'Do the two training paths agree on a velocity?',
    [['Time', [0, 0.25, '1/3', 0.5, 1], '1/3'], revealControl],
    (time, show) => {
      if (show === 'Hidden') return 'Predict the positions and velocities of both paths, then choose Reveal.';
      const t = time === '1/3' ? 1 / 3 : +time;
      const x = 1 - 3 * t;
      const field = x * (5 * t - 1) / ((1 - t) ** 2 + 4 * t * t);
      return 'Positions ' + fixed(x) + ' and ' + fixed(-x) + '. Path velocities −3 and +3. ' +
        (x === 0 ? 'They cross here. Their mean and the Gaussian flow velocity are both 0.' :
          'The Gaussian flow gives ' + fixed(field) + ' and ' + fixed(-field) + ' at these two positions.');
    });

  experiment('17-2', 'Which English word gets the most weight?',
    [['French output', ['la', 'maison', 'rouge'], 'maison']], word => {
      const row = {la: [80, 10, 10], maison: [10, 15, 75], rouge: [5, 90, 5]}[word];
      const words = ['the', 'red', 'house'];
      return words.map((w, i) => w + ' ' + row[i] + '%').join(' + ') +
        ' = 100%. Strongest match: ' + words[row.indexOf(Math.max(...row))] + '.';
    });

  experiment('18-1', 'Can the order of two operations change the letter count?',
    [['Middle frame', ['Blank', 'A']], ['First operation', ['Merge repeats', 'Erase blanks']]],
    (middle, first) => {
      const input = middle === 'Blank' ? 'A_A' : 'AAA';
      const merge = path => path.replace(/A+/g, 'A');
      const erase = path => path.replace(/_/g, '');
      const a = first === 'Merge repeats' ? merge : erase;
      const b = a === merge ? erase : merge;
      return input + ' → ' + a(input) + ' → ' + b(a(input)) + '. CTC gives ' + erase(merge(input)) + '.';
    });

  experiment('18-2', 'How much probability reaches this cell?',
    [['Frame', [1, 2, 3], 3], ['Column', ['Before A', 'Writing A', 'After A'], 'Writing A']],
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

  experiment('19-1', 'How many embedding rows does lower need?',
    [['Merges applied', [0, 1, 2]]], count => {
      const ids = {l: 108, o: 111, w: 119, e: 101, r: 114, lo: 256, low: 257};
      const pieces = [...'lower'];
      for (let i = 0; i < Number(count); i++) pieces.splice(0, 2, pieces[0] + pieces[1]);
      return pieces.join(' · ') + ' → ' + pieces.length + ' pieces. Example IDs: ' +
        pieces.map(piece => ids[piece]).join(', ') + '.';
    });

  experiment('19-2', 'How much of the total weight comes from this path?',
    [['Pieces', ['ab', 'a + b']]], path => {
      const weight = path === 'ab' ? 0.2 : 0.4 * 0.4;
      return (path === 'ab' ? '0.20' : '0.40 × 0.40 = 0.16') + ' out of 0.36, or ' +
        (100 * weight / 0.36).toFixed(1) + '% of the weight for ab.';
    });

  experiment('20-1', 'Which starting values can reach node zero by this round?',
    [['Rounds', [0, 1, 2, 3, 4]]], rounds =>
      [0, 1, 2, 3, 4].map(node => node + (node <= rounds ? ' ✓' : ' ×')).join('   ') +
      '. ✓ can influence node zero. × still too far away.');

  experiment('20-2', 'Do self-loops matter if the center value is zero?',
    [['Self-loops', ['On', 'Off']]], loops => {
      const extra = loops === 'On' ? 1 : 0;
      const edge = 1 + extra, center = 2 + extra;
      return 'Degrees: ' + [edge, center, edge].join(', ') + '. Center: (1 + 2) / √' +
        edge * center + ' = ' + (3 / Math.sqrt(edge * center)).toFixed(3) +
        '. The center contributes zero, but its degree changes the other weights.';
    });

  experiment('21-1', 'Which words may the decoder consult?',
    [['Predict', ['la', 'maison', 'rouge']]], word => {
      const target = ['begin', 'la', 'maison', 'rouge'];
      return 'Source: the red house. Allowed target prefix: ' + target.slice(0, target.indexOf(word)).join(' ') +
        '. Next word: ' + word + '.';
    });

  experiment('21-2', 'Can changing the last word affect earlier outputs?',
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
      return 'Equal scores give every visible position the same weight, so each output is the average of the values it may read. ' +
        'Values 0, 1, 3, 2, ' + (edited ? 5 : 1) +
        '. First four outputs with the: ' + earlier(1) + '. Selected: ' + earlier(edited ? 5 : 1) + '.';
    });
})();
