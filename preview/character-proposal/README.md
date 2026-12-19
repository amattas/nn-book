# The people behind the ideas

Concept art for A History of Neural Networks. These are stylized portraits and proposed costumes. The dates identify papers. The clothes and hair do not claim to reproduce appearances in those years.

## Look first

- cast.png pairs each researcher with a chapter and a selected paper. Mina and Leo are fictional readers.
- palette.png shows six hairstyles, six outfits, six skin tones, six hair colors and the book accents.
- example.png tries the idea in Chapter 4. Report 01 wins both times. The word “log” adds one to every score, so removing it leaves the order unchanged.

## Page treatment

Use a small named researcher beside a short history note when the person helps explain a decision or discovery. Give credit to collaborators in the note. Keep invented dialogue with Mina and Leo. A thought has a dotted tail. A spoken line has a pointed tail. Either reader can ask or answer. Let a comparison or question do the teaching. Leave the page clear when a figure already does that job.

## Artwork and color

Each character SVG uses a 40 × 44 grid. The transparent PNG is enlarged 24 times to 960 × 1056. The parts directory uses the same registration and scale. Stack the back hair, clothes, face, expression, glasses, remaining features and front hair in that order. The full SVG keeps these layers in named groups. Allow for overlap at collars and glasses when swapping parts. The four blank bubbles have transparent surroundings and a white or pale yellow interior. Place text separately.

The color values in palette.json use sRGB hexadecimal RGB. The S rows run light to dark and the H rows run dark to light. The HEX file contains one color per line. Use the navy outline, a single bright garment accent and solid blocks of shade. Enlarge with nearest-neighbor scaling and align edges to whole pixels. The three review boards are 1920 × 1080.

For a video editor, import a transparent portrait as an overlay, add the bubble and place captions on a separate text layer. Keep portraits and captions inside the frame's safe area. For a generator, supply the palette sheet and one fictional character reference together. Place typography in the editor for consistent spelling.

Example prompt for Mina

> Use the attached Mina portrait as the character reference. Keep her twin puffs, gold earrings, rose hoodie, skin tones, navy outlines and square pixels. Chest-up view on a 40 by 44 pixel grid. Keep the camera still. Mina looks up at a blank thought bubble on the right. Use flat fills and crisp edges. Leave the lettering out.

To regenerate the files, run node draw.cjs with Node.js and librsvg's rsvg-convert installed. The SVG boards use Arial with a sans-serif fallback. The delivered PNGs preserve the preview typography.

## Research notes

- Frank Rosenblatt, [The perceptron](https://doi.org/10.1037/h0042519), 1958.
- Karen Spärck Jones, [A statistical interpretation of term specificity and its application in retrieval](https://doi.org/10.1108/eb026526), 1972.
- David Rumelhart, Geoffrey Hinton and Ronald Williams, [Learning representations by back-propagating errors](https://doi.org/10.1038/323533a0), 1986.
- Olga Russakovsky, Jia Deng, Hao Su, Jonathan Krause, Sanjeev Satheesh, Sean Ma, Zhiheng Huang, Andrej Karpathy, Aditya Khosla, Michael Bernstein, Alexander Berg and Fei-Fei Li, [ImageNet large scale visual recognition challenge](https://doi.org/10.1007/s11263-015-0816-y), 2015.
