"""Export Chapter 1's TikZ timeline for video. Run with Python 3 and fonttools."""
from math import cos, pi, sin
import re
from pathlib import Path
from xml.sax.saxutils import escape

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
chapter = (ROOT / 'chapters/01.tex').read_text()
palette = dict(re.findall(r'\\definecolor{(\w+)}{HTML}{(\w+)}', (ROOT / 'manuscript/style/design.tex').read_text()))
events = re.findall(r'\\itemrow{(\d+)}{(-?\d+)}{-?1}{(\w+)}{([^}]+)}{([^}]+)}', chapter)
assert len(events) == 31, 'Rebalance the three scenes if the milestone count changes.'
# Translate the book's straight runs and cubic bends into horizontal paths.
drawing = chapter.split(r'\begin{tikzpicture}', 1)[1].split(r'\def\itemrow', 1)[0]
rails = re.findall(r'\\draw\[(\w+)(?:,(?:line width|edged)=\d+pt)?\] ([^;]+);', drawing)
font = TTFont(ROOT / 'fonts/IBMPlexSans_700Bold.ttf')
glyphs = font.getGlyphSet()
cmap = font.getBestCmap()
units = font['head'].unitsPerEm
navy = '#' + palette['navy']


def width(text, size):
    return sum(glyphs[cmap[ord(c)]].width for c in text) * size / units


def label(text, x, y, size, color=navy, anchor='center'):
    """Outline the type so video editors need no installed fonts."""
    x -= width(text, size) * {'center': .5, 'left': 0, 'right': 1}[anchor]
    scale = size / units
    pen = SVGPathPen(glyphs, ntos=lambda v: str(round(v, 2)))
    for char in text:
        glyph = glyphs[cmap[ord(char)]]
        glyph.draw(TransformPen(pen, (scale, 0, 0, -scale, x, y + size * .34)))
        x += glyph.width * scale
    return f'<path aria-label="{escape(text)}" fill="{color}" d="{pen.getCommands()}"/>'


# Ten milestones on each of the first two screens and eleven on the last.
def xpos(row):
    section = min(2, int((row - 1) // 10))
    return section * 1920 + 212 + (row - 1 - section * 10) * 1496 / (9 if section < 2 else 10)


def path_data(tikz, pitch, project=xpos):
    def point(match):
        lane, row = map(float, match.groups())
        return f'{project(row):.2f} {lane * pitch / 6:.2f}'
    path = re.sub(r'\(([-.\d]+),([-.\d]+)\)', point, tikz)
    return 'M' + path.replace('--', 'L').replace('.. controls', 'C').replace('and', '').replace('..', '')


# Manual spacing leaves room for names on neighboring branches.
positions = (110, 230, 265, 295, 400, 560, 575, 590, 705, 715, 745,
             765, 784, 925, 1004, 1010, 1040, 1070, 1090, 1180, 1250,
             1310, 1350, 1370, 1390, 1500, 1595, 1650, 1690, 1760, 1810)


def overview_x(row):
    i = int(row) - 1
    if i == len(positions) - 1:
        return positions[i]
    return positions[i] + (row-i-1) * (positions[i+1]-positions[i])


def branches(pitch, weight, project):
    shapes = []
    for hue, line in rails:
        if project is overview_x and hue == 'sky':
            # Keep the fork clear of the Transformer label on the compact canvas.
            line = line.replace('(-12,19.65) and (0,18.65)', '(-12,18.55) and (0,18.25)')
        d = path_data(line, pitch, project)
        w = weight * (1.8 if hue == 'coral' else 1)
        shapes.append(f'<path d="{d}" fill="none" stroke="#{palette[hue]}" stroke-width="{w}"/>')
    return shapes


lanes = {
    'coral': 'Main path', 'sky': 'Text', 'iris': 'Memory', 'jade': 'Vision',
    'sun': 'Generation', 'rose': 'Experts', 'lime': 'Feedback', 'slate': 'Graphs',
    'plum': 'Loops',
}


def marker(hue, x, y, radius):
    """Use Chapter 1's symbols so adjacent branches survive grayscale export."""
    r = radius
    if hue == 'coral':
        shape = f'circle r="{r}"'
    elif hue in ('sky', 'slate'):
        w, h = (.85*r, .85*r) if hue == 'sky' else (1.25*r, .65*r)
        shape = f'rect x="{-w}" y="{-h}" width="{2*w}" height="{2*h}" rx="{r/8}"'
    else:
        sides = {'iris': 4, 'jade': 3, 'lime': 3, 'sun': 6, 'rose': 5, 'plum': 10}[hue]
        start = pi/2 if hue == 'lime' else -pi/2
        points = []
        for i in range(sides):
            a = start + i * 2*pi / sides
            d = r * (.53 if hue == 'plum' and i % 2 else 1.14)
            points.append(f'{d*cos(a):.2f},{d*sin(a):.2f}')
        shape = 'polygon points="' + ' '.join(points) + '"'
    return (f'<{shape} transform="translate({x} {y})" stroke="{navy}" '
            f'stroke-width="{r*.21}" stroke-linejoin="round" fill="#{palette[hue]}"/>')


def legend(y):
    return [marker(hue, x, y, 11) + label(name, x+23, y, 24, anchor='left')
            for x, (hue, name) in zip(range(100, 1920, 198), lanes.items())]


def frontier(project, section=None):
    row = float(re.search(r'\\def\\frontierrow\{([\d.]+)\}', chapter)[1])
    years = re.search(r'\\def\\frontieryears\{([^}]+)\}', chapter)[1].replace('--', '–')
    x = project(row)
    if section is not None and x // 1920 != section:
        return []
    compact = project is overview_x
    y, end, size = (-420, 399, 24) if compact else (-480, 241, 30)
    leader = f'M{x} {y + size}' if compact else f'M{x+15} {y + size} V-207 H{x}'
    return ['<g id="research-frontier">',
            label(f'Research frontier · {years}', x, y, size),
            f'<path d="{leader} V{end}" fill="none" stroke="{navy}" '
            'stroke-width="2.5" stroke-dasharray="10 9"/>', '</g>']


def overview_chart():
    pitch = 94
    shapes = frontier(overview_x) + branches(pitch, 10, overview_x)
    below = {2, 4, 8, 9, 11, 12, 14, 15, 16, 17, 21, 23, 28, 30, 31}
    shifts = {1: 30, 4: -26, 5: -14, 11: -70, 12: 30, 14: -12,
              15: 60, 17: -23, 20: -8, 22: 10, 24: -26, 25: -20,
              26: 0, 27: 82, 28: -12, 30: -34, 31: -78}
    name_dx = {4: -28, 5: -39, 11: -38, 15: 32, 17: -48,
               20: 2, 24: -25, 25: -22, 27: 90, 28: -26, 31: 24}
    sizes = {1: 23, 5: 23, 6: 22, 11: 23, 14: 23, 20: 22, 21: 24, 24: 23, 26: 19, 27: 22, 28: 20, 31: 23}
    for index, lane, hue, date, name in events:
        row = int(index)
        x, y = overview_x(row), int(lane)*pitch/6
        color = '#' + palette[hue]
        sign = 1 if row in below else -1
        tx, ty = x+shifts.get(row, 0), y+sign*33
        size = min(sizes.get(row, 25), 254/width(name, 1))
        shapes.append(f'<g id="event-{row}"><title>{name} · {date}</title>')
        if abs(tx-x) > 46:
            shapes.append(f'<path d="M{x} {y} L{tx} {ty}" stroke="{color}" stroke-width="2.5"/>')
        shapes.append(marker(hue, x, y, 13))
        shapes.append(f'<rect x="{tx-39}" y="{ty-14}" width="78" height="28" rx="14" fill="white"/>')
        shapes.append(f'<rect x="{tx-39}" y="{ty-14}" width="78" height="28" rx="14" fill="{color}" fill-opacity=".32"/>')
        shapes.append(label(date, tx, ty, 20))
        if name == 'Recurrent depth':
            for i, word in enumerate(name.split()):
                shapes.append(label(word, tx, ty - 49 + i * 21, size))
        else:
            shapes.append(label(name, tx+name_dx.get(row, 0), ty+sign*29, size))
        shapes.append('</g>')
    return '\n'.join(shapes)


def scene(section):
    pitch, weight, radius = 46, 16, 22
    shapes = frontier(xpos, section) + branches(pitch, weight, xpos)
    for index, lane, hue, date, name in events:
        row = int(index)
        if section is not None and min(2, (row - 1) // 10) != section:
            continue
        x, y = xpos(row), float(lane) * pitch / 6
        color = '#' + palette[hue]
        sign = -1 if row % 2 else 1
        if name == 'RSI':
            name = 'Recursive self-improvement'
        size, date_size, offset = 40, 36, 292
        dy = sign * offset
        h, w = 62, 166
        shapes.append(f'<g id="event-{row}"><title>{name} · {date}</title>')
        shapes.append(f'<path d="M{x} {y} V{dy-sign*h/2}" stroke="{color}" stroke-width="4"/>')
        shapes.append(marker(hue, x, y, radius))
        shapes.append(f'<rect x="{x-w/2}" y="{dy-h/2}" width="{w}" height="{h}" rx="{h/2}" fill="{color}" fill-opacity=".32"/>')
        shapes.append(label(date, x, dy, date_size))
        max_width = 330 if len(name.split()) == 1 else 270
        lines = [name]
        if width(name, size) > max_width:
            words = name.split()
            opts = [(' '.join(words[:i]), ' '.join(words[i:])) for i in range(1, len(words))]
            if opts:
                lines = min(opts, key=lambda pair: max(width(l, size) for l in pair))
        size = min(size, max_width / max(width(l, 1) for l in lines))
        for j, line in enumerate(lines):
            cy = dy + sign * 80 + (j if sign > 0 else j+1-len(lines))*50
            shapes.append(label(line, x, cy, size))
        shapes.append('</g>')
    return '\n'.join(shapes)


def export(filename, overview=False, section=None):
    width_px = 1920 if overview or section is not None else 5760
    title = re.search(r'\\node.*?\) \{([^}]+)\};', drawing)[1]
    years = re.search(r'\\def\\timelineyears\{([^}]+)\}', chapter)[1].replace('--', ' – ')
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_px}" height="1080" viewBox="0 0 {width_px} 1080" stroke-linecap="round" role="img">',
           f'<title>{title}</title>', '<rect width="100%" height="100%" fill="white"/>']
    if overview:
        svg += [label(title, 80, 64, 54, anchor='left'),
                label(years, 1840, 64, 38, '#006E70', 'right')]
        svg += legend(106)
        svg += ['<path d="M80 133h1760" stroke="#CADEDF" stroke-width="2"/>',
                '<g transform="translate(0 584)">', overview_chart(), '</g>']
    else:
        svg += [f'<g transform="translate({-1920*(section or 0)} 540)">', scene(section), '</g>']
        svg += legend(1030)
    (OUT / filename).write_text('\n'.join(svg + ['</svg>\n']))


if __name__ == '__main__':
    export('timeline.svg', overview=True)
    export('timeline-pan.svg')
    for i in range(3):
        export(f'timeline-{i+1}.svg', section=i)
