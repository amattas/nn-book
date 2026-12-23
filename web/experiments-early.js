// Keep calculations local. The print diagram remains the point of comparison.
(() => {
  const range = (n, start = 0) => Array.from({length: n}, (_, i) => start + i);
  const signed = n => (n > 0 ? '+' : '') + n;
  const sigmoid = s => 1 / (1 + Math.exp(-s));

  function compare(id, question, label, groups) {
    experiment(id, question, [[label, Object.keys(groups)]], choice => groups[choice]);
  }
  compare('objectives', 'Who supplies the target?', 'Source', {
    'People': 'In 1958 people supplied the correct decision. In 2022 they ranked answers to teach a reward model.',
    'The example itself': 'In 1988 an autoassociator copied its input. In 2018 BERT predicted hidden words. In 2021 a masked autoencoder filled in missing image patches.',
    'An outcome': 'REINFORCE (1992) and Deep Q-network (December 2013) both learn from rewards that can arrive after the action.'
  });
  compare('branches', 'What changed in the same month?', 'Date', {
    'June 2018': 'GPT predicted text before adapting to a task. Neural ODE represented a continuous rate of change between states.',
    'May 2020': 'Retrieval added passages to the input. In-context learning used examples in the prompt.'
  });
  compare('efficiency', 'What limits this run?', 'Bottleneck', {
    'Weight storage': 'Distillation trains a smaller model. QLoRA stores frozen weights in four bits each.',
    'Data movement': 'FlashAttention moves fewer scores through main memory. Grouped queries share earlier keys and values.',
    'Work per answer': 'Speculative decoding checks several proposed tokens together. Test-time compute can spend more work on harder inputs.'
  });

  experiment('02-1', 'Can you finish within half an hour?',
    [['Problems', [1, 4, 5, 7, 8, 10, 12], 5], ['Difficulty', [1, 2, 3], 3]],
    (n, d) => 'Problems contribute ' + n*2 + ' minutes. Difficulty adds ' + d*5 +
      '. Total ' + (n*2 + d*5) + ' minutes.');
  experiment('02-2', 'How far is each assignment from the prediction?',
    [['Assignment', ['A', 'B', 'C', 'D']], ['Count weight u', [0, 1, 5]], ['Difficulty weight v', [0, 1, 10.5]]],
    (name, u, v) => {
      const times = {A: 12, B: 21, C: 32, D: 43};
      const change = key => ('BD'.includes(key) ? +u : -u) + ('CD'.includes(key) ? +v : -v);
      const estimate = 27 + change(name);
      return name + ' took ' + times[name] + ' minutes. Predicted ' + estimate +
        '. Actual minus prediction is ' + signed(times[name] - estimate) +
        '.\nChanges from 27: ' + Object.keys(times).map(k => k + ' ' + signed(change(k))).join(', ') + '.';
    });
  experiment('02-3', 'Predict the next weight. Will the loss fall?',
    [['Tangent at u', range(11), 2], ['Step size', [0.5, 1, 1.5, 2, 3]],
      ['Show', ['Slope', 'Take a step']]],
    (u, rate, mode) => {
      const slope = u - 5;
      const loss = x => 55.25 + (x - 5)**2 / 2;
      const next = u - rate * slope;
      return 'Slope ' + slope + '. Loss ' + loss(u) + '.' + (mode === 'Slope' ? '' :
        '\nNext u = ' + next + '. Loss ' + loss(next) + '.' + ((next-5)*slope < 0 ? ' You crossed the minimum.' : ''));
    });
  experiment('02-4', 'How large is the drop?', [['Left rectangles', [1, 2, 5, 10, 25, 50, 100], 5]],
    n => 'Estimated drop ' + (12.5 + 12.5/n) + '. Exact drop 12.5. Overestimate ' + 12.5/n + '.');

  // Trace one derivative at a time, from the output toward a weight.
  function backward(id, rows) {
    experiment(id, 'Predict the slope before revealing it.',
      [['Back to', Object.keys(rows)], ['Show', ['Inputs', 'Result']]],
      (key, reveal) => {
        const [arriving, local, source] = rows[key];
        return 'Arriving slope ' + arriving + '. Local multiplier ' + local + ' from ' + source + '.' +
          (reveal === 'Result' ? '\nSlope for ' + key + ' = ' + arriving * local + '.' : '');
      });
  }
  backward('02-5', {
    'Error': [1, -16, 'the saved error 27 − 43'],
    'Prediction': [-16, 1, 'subtracting the target'],
    'Difficulty weight': [-16, 1, 'the saved coded difficulty x̃2']
  });
  experiment('02-6', 'Where does a one-point change matter most?',
    [['Center score', [-4, -3, -2, -1, 0, 1, 2, 3, 4], 0]], center => {
      const p = sigmoid(center - 0.5), q = sigmoid(+center + 0.5);
      return 'Probability moves from ' + p.toFixed(4) + ' to ' + q.toFixed(4) + '. Change ' + (q-p).toFixed(4) + '.';
    });
  experiment('03-1', 'Does this package raise the flag?',
    [['Beam 1 blocked', [0, 1], 1], ['Beam 2 blocked', [0,1]], ['Cutoff', [0.5, 1, 1.5, 2], 1.5]],
    (x, y, b) => {
      const score = +x + +y - b;
      return 'Score after cutoff ' + score + '. Decision bit ' + Number(score >= 0) + '.' +
        (score === 0 ? ' A tie raises the flag and triggers a training correction.' : '');
    });
  experiment('04-1', 'Which information survives the swap?',
    [['Report', ['event disk disk', 'disk event disk', 'disk disk event']]],
    report => 'IDs [' + report.split(' ').map(word => word === 'event' ? 2 : 1).join(', ') +
      ']. Counts [0, 2, 1, 0] in cache, disk, event, tape order.');
  experiment('04-2', 'How close is the document to the disk query?',
    [['Disk', [0, 1, 2, 3, 4], 1], ['Cache', [0, 1, 2, 3, 4], 1]], (disk, cache) => {
      const norm = Math.hypot(disk, cache);
      return norm ? 'Length ' + norm.toFixed(4) + '. Projection of the unit vector onto disk = cosine ' +
        (disk/norm).toFixed(4) + '.' : 'The zero vector has no direction. Cosine is undefined.';
    });

  const memory = [1,0,1,0];
  experiment('05-1', 'Which record does a downhill repair reach?',
    [...memory.map((bit, i) => ['Bit ' + (i+1), [0, 1], i === 1 ? 1 : bit]),
     ['Visit order', ['1234', '4321', '2134', '3412']], ['Visits', range(5)]],
    (...args) => {
      const state = args.slice(0,4).map(Number);
      const mismatch = i => state[i] !== memory[i];
      const show = () => {
        const k = range(4).filter(mismatch).length;
        return state.join('') + ' (energy ' + (4 - (4-2*k)**2)/8 + ')';
      };
      const trace = [show()];
      for (const position of args[4].slice(0, +args[5])) {
        const i = position - 1;
        const others = range(4).filter(j => j !== i && mismatch(j)).length;
        state[i] = others >= 2 ? 1 - memory[i] : memory[i];
        trace.push('Visit ' + position + ' → ' + show());
      }
      return trace.join('\n');
    });
  experiment('05-2', 'In the two-spin example in “Why the difference between the phases is the gradient”, what correlation drives the update?',
    [['Observation', ['++', '+−', '−+', '−−']], ['Mode', ['Clamped', 'Free']]],
    (obs, mode) => {
      const product = obs[0] === obs[1] ? 1 : -1;
      return mode === 'Free' ? 'Free correlation (6 − 2)/8 = 0.5. Compare the fixed pair with this average.' :
        'Fixed correlation ' + product + '. Subtract free correlation 0.5 for a gradient of ' + (product-.5) + '.';
    });
  backward('06-2', {
    'First helper': [-0.3775, 1, 'output weight 1'],
    'First helper before clipping': [-0.3775, 1, 'saved weighted sum plus offset, which is positive'],
    'First input weight': [-0.3775, 1, 'input x₁ = 1'],
    'Second input weight': [-0.3775, 0, 'input x₂ = 0']
  });
  experiment('07-1', 'Which signed products survive the slide?',
    [['Row', [0,1]], ['Column', [0,1]]], (i, j) => {
      const image = [[1,3,3],[0,2,2],[1,1,1]];
      const products = [i, +i+1].flatMap(r => [-image[r][j], image[r][+j+1]]);
      return 'Products [' + products.join(', ') + ']. Output (' + i + ', ' + j + ') = ' +
        products.reduce((a,b) => a+b) + '.';
    });
  experiment('08-1', 'Predict the previous bit before revealing it.',
    [['Stream', ['011', '111', '101', '010']], ['Step', [2,3]], ['State', ['Carry', 'Reset to zero']],
      ['Show', ['Input', 'Answer']]],
    (stream, t, mode, reveal) => {
      const previous = stream[t-2];
      const guess = mode === 'Carry' ? previous : '0';
      return 'Input ' + stream[t-1] + ' at step ' + t + '.' + (reveal === 'Answer' ?
        '\nPrinted ' + guess + '. Previous bit ' + previous + (guess === previous ? '. Correct.' : '. Incorrect.') : '');
    });
  experiment('08-2', 'How much sensitivity survives?',
    [['Gain', [0.5, 0.8, 0.9, 1, 1.1, 1.2], 0.8], ['Steps', [0, 1, 5, 10, 20, 50, 100], 20]],
    (g, n) => 'Sensitivity ' + (g**n).toPrecision(3) + '. Height on the log₁₀ scale ' + (n*Math.log10(g)).toFixed(3) + '.');
  experiment('09-1', 'Where does the average command point?',
    [['Drivers turning left out of four', [0, 1, 2, 3, 4], 2]], left => {
      const mean = 1 - left/2;
      return 'Mean ' + mean + '. ' + (mean === 0 ? 'Straight into the crate.' :
        'Points ' + (mean < 0 ? 'left' : 'right') + ' by ' + Math.abs(mean) + ' unit' + (Math.abs(mean) === 1 ? '' : 's') + '. Check clearance before choosing a route.');
    });
  experiment('09-2', 'Which expert will get more credit?',
    [['Left gate share', [0.25, 0.5, 0.75], 0.5], ['Target', ['Hidden', '−1', '0', '+1']]],
    (g, y) => {
      const gate = 'Gate shares ' + g + ' and ' + (1-g) + '.';
      if (y === 'Hidden') return gate + ' Predict credit for means −1 and 1 with unit noise.';
      const left = g * Math.exp(-((Number(y.replace('−','-'))+1)**2)/2);
      const right = (1-g) * Math.exp(-((Number(y.replace('−','-'))-1)**2)/2);
      return gate + ' Credits ' + (left/(left+right)).toFixed(3) + ' and ' + (right/(left+right)).toFixed(3) + '.';
    });
  experiment('09-3', 'Does balanced traffic mean balanced execution?',
    [['Assignment', ['Soft', 'Largest share']]],
    mode => mode === 'Soft' ? 'Both gates have mean shares 0.5 and 0.5.' :
      'Break ties by lowest index. A sends 4–0. B sends 2–2.');

  experiment('10-1', 'Does the cell still remember a hidden pulse?',
    [['Keep', [0.9, 0.99, 0.999], 0.99], ['Output gate', ['Close then reopen', 'Open', 'Closed']]],
    (f, mode) => {
      const times = [0, 1, 25, 50, 75, 100];
      const cell = times.map(t => .4 * f**t);
      const visible = cell.map((value,i) => {
        const open = mode === 'Open' || (mode === 'Close then reopen' && (i === 0 || i === times.length-1));
        return (open ? .5 : 1e-6) * Math.tanh(value);
      });
      const bars = series => series.map(v => '▁▂▃▄▅▆▇█'[Math.round(7*v/.4)]).join('');
      return 'Steps ' + times.join(', ') + '. Common scale 0 to 0.4.' +
        '\nStored ' + bars(cell) + ' ends at ' + cell.at(-1).toPrecision(5) +
        '.\nVisible ' + bars(visible) + ' ends at ' + visible.at(-1).toPrecision(5) + '.';
    });
  experiment('10-2', 'Can a reset erase the retained branch?',
    [['Reset r', [0, 0.5, 1]], ['Keep z', [0, 0.5, 0.99, 1], 0.99]],
    (r, z) => {
      const candidate = Math.tanh(r*.8);
      return 'Old state 0.8, zero input, unit weights. Candidate ' + candidate.toFixed(4) +
        '. Retained ' + (.8*z).toFixed(4) + '. New state ' + (.8*z+(1-z)*candidate).toFixed(4) + '.';
    });
})();
