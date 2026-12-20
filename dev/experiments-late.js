// Each experiment stands on its own. Never hide the evidence in print.
(() => {
  const fixed = (x, digits = 2) => Number(x).toFixed(digits);
  const clue = (id, crop, description) => {
    const image = document.querySelector('img[src="assets/' + id + '.svg"]');
    if (!image) return () => {};
    const alt = image.alt;
    let covered = false;
    function display(mask) {
      image.style.clipPath = mask ? crop : '';
      image.alt = mask ? description : alt;
    }
    window.addEventListener('beforeprint', () => display(false));
    window.addEventListener('afterprint', () => display(covered));
    return mask => { covered = mask; display(mask); };
  };

  const roles = clue('21-1', 'inset(17% 0 0)',
    'A yellow head crop, a dimmed yellow bird, a grey wing crop and a flipped grey bird.');
  experiment('21-1', 'Which whole bird did the crop come from?',
    [['Query', ['Head', 'Wing']], ['Partner', ['Choose', 'Dimmed', 'Flipped']]],
    (query, choice) => {
      // The printed role labels refer to the head query only.
      roles(choice === 'Choose' || query === 'Wing');
      if (choice === 'Choose') return 'Compare the feathers in the ' + query.toLowerCase() + ' crop with the two whole birds.';
      const match = query === 'Head' ? 'Dimmed' : 'Flipped';
      return (match === choice ? 'Correct. ' : 'Look again. ') + query + ' crop and ' + match.toLowerCase() +
        ' bird are partners. The other two views are rivals.';
    });

  experiment('21-2', 'When does the target move?',
    [['Stage', ['Start', 'Optimizer step', 'Moving average']]],
    stage => {
      if (stage === 'Start') return 'Start both weights at 2. The optimizer will move the online weight to 5.';
      if (stage === 'Optimizer step') return 'Online weight 5. Target still 2. Its gradient is blocked.';
      return 'Online weight 5. Target 0.9 × 2 + 0.1 × 5 = 2.3.';
    });

  const verb = clue('22-1', 'inset(0 40% 0 0)', 'Both models see “the” before a missing noun.');
  experiment('22-1', 'Which word does the verb give away?',
    [['Verb', ['Hidden', 'Visible', 'Swapped in the test']]],
    mode => {
      verb(mode !== 'Visible');
      if (mode === 'Hidden') return '“The ___” could be bat or bank. Prefix loss 0.69315 nats.';
      if (mode === 'Visible') return '“The ___ lent” suggests bank. Both-sides loss 0.00504 nats, down from 0.69315.';
      return '“The ___ flew” now requires bank. Both-sides loss rises to 5.294 nats. Prefix loss stays at 0.69315.';
    });

  experiment('22-2', 'Can you lower loss at fixed training cost?',
    [['Billion weights', [0.5, 0.25, 1, 2, 4]]],
    n => {
      const loss = n ** -0.43 + n ** 0.43;
      return fixed(1 / n) + ' billion tokens. Predicted loss ' + fixed(loss, 3) +
        (+n === 1 ? ', the minimum.' : '. Try ' + (+n < 1 ? 'more' : 'fewer') + ' weights.');
    });

  experiment('23-1', 'Which desk receives the bag after rounding?',
    [['Step', [0.25, 0.2, 0.1, 0.05, 0.01]]],
    step => {
      const [train, bus] = [0.49, 0.51].map(value => step * Math.round(value / step));
      return 'Train ' + fixed(train) + ', bus ' + fixed(bus) + '. ' +
        (train === bus ? 'Tie. First desk wins, so the bag goes to the train.' : 'The bus desk wins.');
    });

  experiment('23-2', 'Does training on coach fix dock?',
    [['Word', ['Coach', 'Dock']], ['Rank-one update', ['Off', 'On']]],
    (word, update) => {
      if (word === 'Dock') return 'Ferry score 1.00, target 0.94. Error 0.06. The update reads only the coach column.';
      return update === 'Off' ? 'Train 0.50, bus 0.50. Train wins the tie.' :
        'Train 0.49, bus 0.51. Both errors are zero. Now try dock.';
    });

  experiment('24-1', 'When does the winning score get no gradient?',
    [['Top k', [2, 1, 3]], ['Keep weights', ['Renormalized', 'Original']]],
    (k, mode) => {
      const shares = [3, 1, 0.5].slice(0, +k);
      const denominator = mode === 'Original' ? 4.5 : shares.reduce((x, y) => x + y);
      const y = shares.reduce((sum, weight, i) => sum + weight * [2, -1, 4][i], 0) / denominator;
      const gradient = (y - 1) * 3 / denominator * (2 - y);
      return 'Output ' + fixed(y, 4) + '. For target 1 the loss gradient on the first score is ' +
        fixed(gradient, 6) + (gradient === 0 ? '. The sole weight stays at 1.' : '.');
    });

  experiment('24-2', 'Can empty slots rescue a busy expert?',
    [['Slots per expert', [2, 3, 5]]],
    slots => 'Loads 5, 1, 1, 1. Expert one has ' + (5 - slots) + ' overflows. The other three have ' +
      (3 * (slots - 1)) + ' idle slots in total. There is no rerouting.');

  // Use one reproducible noise field so the level is the only thing that changes.
  const house = document.createElement('canvas');
  house.width = house.height = 210;
  house.style.cssText = 'display:block;max-width:100%;height:auto;margin:.75rem auto';
  house.setAttribute('role', 'img');
  const doorway = experiment('25-1', 'When does the doorway disappear on this fixed noise pattern?',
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
      house.setAttribute('aria-label', percent + '% noise on a house. ' + summary);
      return summary;
    });
  if (doorway) doorway.append(house);

  experiment('25-3', 'Do the two training paths agree on a velocity?',
    [['Time', ['1/3', 0, 0.25, 0.5, 1]]],
    time => {
      const t = time === '1/3' ? 1 / 3 : +time;
      const x = 1 - 3 * t;
      const field = x * (5 * t - 1) / ((1 - t) ** 2 + 4 * t * t);
      return 'Positions ' + fixed(x) + ' and ' + fixed(-x) + '. Path velocities −3 and +3. ' +
        (x === 0 ? 'They cross here. Their mean and the Gaussian flow velocity are both 0.' :
          'The Gaussian flow gives ' + fixed(field) + ' and ' + fixed(-field) + ' at these two positions.');
    });

  const chair = clue('26-1', 'inset(0 0 54% 0)', 'A shows black and white dog heads. B reverses them.');
  experiment('26-1', 'Which dog is behind the chair in picture A?',
    [['Prediction', ['Choose', 'Black', 'White']], ['Evidence', ['Covered', 'Reveal']]],
    (guess, evidence) => {
      chair(evidence === 'Covered');
      if (evidence === 'Covered') return 'The tags match in A and B. Make a prediction, then reveal the lower halves.';
      return (guess === 'Choose' ? '' : guess === 'Black' ? 'Correct. ' : 'Check the chair edge. ') +
        'The chair covers the black dog in A and the white dog in B.';
    });

  experiment('26-2', 'After shuffling, which piece was just below the top left one?',
    [['Position labels', ['Removed', 'Attached']], ['Guess', ['Choose', 'A', 'B', 'C', 'D', 'E', 'F']]],
    (labels, guess) => {
      const order = [3, 6, 1, 5, 4, 2];
      const pieces = order.map((position, i) => 'ABCDEF'[i] + (labels === 'Attached' ? ' (e' + position + ')' : ''));
      const prompt = pieces.join(' · ') + '\n';
      if (guess === 'Choose') return prompt + (labels === 'Attached' ? 'Find position 4.' : 'Without labels, all 720 arrangements fit.');
      return prompt + (guess === 'E' ? 'Correct. ' : 'Try E. ') + 'Original grid, top row C F A, bottom row E D B.';
    });

  experiment('27-1', 'What does subtracting a baseline change?',
    [['Baseline', [0, 0.25, 0.75, -2, 3]]],
    b => {
      const a = (1 - b) * 0.25, other = b * 0.75;
      const mean = 0.75 * a + 0.25 * other;
      const variance = 0.75 * (a - mean) ** 2 + 0.25 * (other - mean) ** 2;
      return 'Gradient samples for A and B are ' + fixed(a, 4) + ' and ' + fixed(other, 4) +
        '. Expected gradient 0.75 × ' + fixed(a, 4) + ' + 0.25 × ' + fixed(other, 4) +
        ' = ' + fixed(mean, 4) + '. Variance ' + fixed(variance, 6) + '.';
    });

  experiment('28-1', 'Which store still knows the answer?',
    [['Request', ['Current speed', 'Original speed']], ['Later messages', [0, 9, 10]]],
    (request, count) => {
      const original = request === 'Original speed';
      const value = original ? 2 : 5;
      return 'Full log gives ' + value + '. Single speed variable ' +
        (original ? 'lost 2 when it stored 5.' : 'gives 5.') + ' Last ten lines ' +
        (+count < (original ? 9 : 10) ? 'still include ' + value + '.' : 'have lost the requested line.');
    });

  experiment('28-2', 'How much does the new write disturb the old key?',
    [['Key cosine', [0.6, -0.6, 0, 0.8, 1]]],
    c => 'Before writing, the new key reads ' + fixed(2 * c) + '. Error ' + fixed(5 - 2 * c) +
      '. Old key now reads ' + fixed(2 + c * (5 - 2 * c)) + ' instead of 2. New key reads 5.');

  experiment('29-3', 'Which weights change the time readings?',
    [['Attention share', [0.75, 0.5, 0.25, 1]], ['First expert share', [0.75, 0, 0.5, 1]]],
    (a, w) => {
      const first = 0.8 - 0.6 * a, second = 1 - first;
      const d = 2 * (second - first);
      const z = w * 4 * d + (1 - w) * 2 * d;
      return 'Reads ' + fixed(first) + ' and ' + fixed(second) + ' s. Doubled gap ' + fixed(d) +
        '. Expert outputs ' + fixed(4 * d) + ' and ' + fixed(2 * d) + '. Logit ' + fixed(z) +
        '. Click-first probability ' + fixed(1 / (1 + Math.exp(-z)), 3) + '.';
    });

  experiment('30-1', 'Which paths survive the second move?',
    [['Width', [2, 1, 3, 4]], ['Backward hint', ['Off', 'On']], ['Merge equal states', ['No', 'Yes']]],
    (width, hint, merge) => {
      let paths = [[2]], proposals = 0, trace = '';
      for (let turn = 1; turn <= 3; turn++) {
        const candidates = paths.flatMap(path => {
          const x = path[path.length - 1];
          return [[...path, x + 3], [...path, 2 * x]];
        });
        proposals += candidates.length;
        const priority = x => turn === 2 && hint === 'On' && (x === 7 || x === 11) ? -1 : Math.abs(x - 14);
        candidates.sort((a, b) => priority(a[turn]) - priority(b[turn]));
        paths = candidates.filter((path, i) => merge === 'No' ||
          candidates.findIndex(item => item[turn] === path[turn]) === i).slice(0, +width);
        if (turn === 2) {
          const dropped = candidates.filter(path => !paths.includes(path));
          trace = 'Keep ' + paths.map(p => p[2]).join(', ') + '. Drop ' +
            (dropped.map(p => p[2]).join(', ') || 'none') + '. ';
        }
      }
      return trace + paths[0].join(' → ') + (paths[0][3] === 14 ? ' wins. ' : ' misses. ') +
        proposals + ' proposals' + (hint === 'On' ? ' and 2 predecessor checks.' : '.');
    });

  experiment('30-2', 'Which branch wins the next visit?',
    [['New result for the current player', [-1, 0, 1]]],
    result => {
      const mean = (0.2 + Number(result)) / 2;
      const first = 0.6 + Math.sqrt(10) / 18, second = mean + Math.sqrt(10) / 6;
      return 'After 10 visits the second branch has 2 visits and mean ' + fixed(mean) +
        '. Scores ' + fixed(first, 3) + ' and ' + fixed(second, 3) +
        '. Next visit goes to branch ' + (first > second ? 'one.' : 'two.');
    });

  experiment('31-2', 'What would you do after observing the motor?',
    [['First action', [2, 0, 1, 3]], ['Observation', ['Hidden', 'Normal motor', 'Reversed motor']]],
    (u, mode) => {
      const prediction = 2 + Number(u);
      if (mode === 'Hidden') return 'Predicted state ' + prediction + '. Reveal an observation before replanning.';
      const observed = mode === 'Normal motor' ? prediction : 2 - u;
      if (+u === 0) return 'Observed state 2. Both motors agree at rest. Probe with a nonzero action to learn the direction.';
      const sign = observed > 2 ? 1 : -1;
      const next = sign * (5 - observed) / 1.5;
      return 'Predicted ' + prediction + ', observed ' + observed + '. Use motor sign ' + sign +
        ' and effort price 0.5. Next action ' + fixed(next) + ', predicted state ' + fixed(observed + sign * next) + '.';
    });

  experiment('reference-1', 'How much does each output contribute to the three input gradients?',
    [['First sensitivity', [1, 0, -1, 2]], ['Second sensitivity', [-2, 0, 1, 2]]],
    (a, b) => {
      const first = [+a, 2 * a, 0], second = [-b, 0, 3 * b];
      const total = first.map((x, i) => x + second[i]);
      return 'First row contribution [' + first.join(', ') + ']. Second row [' + second.join(', ') +
        ']. Add them to get Wᵀg = [' + total.join(', ') + '].';
    });
})();
