# SVG Diagram Components and Color Specification

This file is a lightweight component reference for the tutorial SVGs. It does not require every image to use the same layout, but it does require color semantics, text hierarchy, and arrow behavior to stay consistent.

## Pre-generation checks

When creating or redrawing an image, do not decide the canvas in isolation from the page it belongs to. Before starting to write SVG, complete the following in order:

1. Read the target page and the existing images on the same page, and confirm whether the new image serves as the main diagram, a supplementary mechanism diagram, an experiment flow diagram, a matrix, or a timeline; first write down the single question this image must answer.
2. If the same page already has an image with the same role, inherit its `width`, `height`, `viewBox`, title band, outer margins, font size, node height, line width, and arrow specifications directly; do not invent a new set of dimensions.
3. When the same page has no template to inherit from, a horizontal flow diagram uses `1240 × 600` by default; matrices, trees, and timelines may use an independent ratio, but the structural reason for adopting that ratio should be recorded first.
4. List the nodes and edges first: each node carries only one concept, and each edge states whether it is a data flow, a dependency, feedback, or an optional relation; do not add arrows between parallel nodes that have no semantic relation.
5. Estimate the content occupancy boundary. Effective content on the left and right usually covers 80%–92% of the canvas width, and the whitespace at the first and last layers is close to that of other images on the same page; do not enlarge the font size and nodes just because there are few nodes, and do not shrink the main diagram by relying on a large area of blank space.

A generation prompt or maintenance task must contain the following seven items: "target page, image role, inherited diagram-family specification, node list, edge semantics, exception rationale, and acceptance command." If any one of them is missing, fill in the design information first instead of generating the image directly.

## Minimal canvas skeleton

```svg
<svg xmlns="http://www.w3.org/2000/svg"
     width="1240" height="600" viewBox="0 0 1240 600"
     role="img"
     aria-labelledby="title desc">
  <title id="title">Chinese image title</title>
  <desc id="desc">Describe the relation shown in the image in one sentence.</desc>
  <defs>
    <marker id="arrow" markerWidth="10" markerHeight="10"
            refX="8" refY="3" orient="auto">
      <path d="M0,0 L9,3 L0,6 Z" fill="#475569" />
    </marker>
  </defs>
  <rect width="1240" height="600" fill="#F8FAFC" />
</svg>
```

## Component conventions

```css
/* Title, node heading, node body, supporting note */
.title { font-size: 25px; font-weight: 700; }
.heading { font-size: 18px; font-weight: 700; }
.body { font-size: 15px; font-weight: 500; }
.small { font-size: 14px; font-weight: 500; }

/* Nodes and connectors */
.node { stroke-width: 2; rx: 14; }
.flow { stroke: #475569; stroke-width: 2.5; fill: none;
        marker-end: url(#arrow); }
.support { stroke: #94A3B8; stroke-width: 2; fill: none;
           stroke-dasharray: 7 6; marker-end: url(#arrow); }
```

Prefer the following font:

```css
font-family: "Noto Sans CJK SC", "Microsoft YaHei", sans-serif;
```

## Color semantics

| Semantics | Fill color | Border color |
|:---|:---|:---|
| Page background | `#F8FAFC` | — |
| Shared input / precondition | `#DBEAFE` | `#2563EB` |
| Computation / mechanism | `#FEF3C7` | `#D97706` |
| Candidate / feasible | `#DCFCE7` | `#16A34A` |
| Observation / metric | `#E0F2FE` | `#0284C7` |
| Decision / delivery | `#EDE9FE` | `#7C3AED` |
| Warning / adjustment | `#FEF3C7` | `#F59E0B` |
| Rejection / failure | `#FFF1F2` | `#E11D48` |

## Usage rules

1. The main diagram answers "how these concepts relate to each other"; the second diagram answers "how to experiment, compare, or decide."
2. A node should preferably contain only a concept name and one line of explanation; put field lists, parameters, and results in Markdown tables.
3. Use an overview-then-detail structure, and do not add a redundant summary node at the bottom of the image.
4. Connectors must not pass through nodes or text; use straight lines for branches where possible, and increase node spacing when necessary.
5. SVG expresses structural relations only; it does not express speed, memory, or quality gains that have not been measured.
6. After a modification, at minimum run XML validation, the path check, and `git diff --check`.
7. A group of horizontal images on the same page uses the same canvas, aspect ratio, title band, font size, and node scale by default; when a matrix or timeline genuinely needs an exception, keep its independent ratio, but it must pass the page-level scale audit.

## Node, connector, and arrow scale

The following values are based on the default `1240 × 600` horizontal canvas; other canvases scale in proportion to the short side. When a timeline, matrix, or tree diagram genuinely needs to exceed the range, state the structural reason and continue to satisfy the same-page scale audit.

1. A regular concept node is recommended to be `180–280` wide and `68–96` high; a compact node with only one short label may shrink to `140–180` wide. A single regular node should not occupy more than 30% of the canvas width.
2. Nodes at the same layer with the same role should preferably use the same width and height. When the text does not fit, shorten the copy or increase the node width first; do not solve it by enlarging the whole image or doubling the node height.
3. Main-flow connectors default to `stroke-width: 2.5` and supporting relations to `2`; apart from axes, time axes, or an explicitly emphasized trunk, do not use a line width greater than `3`.
4. Regular arrows uniformly use `markerWidth/markerHeight` of `8–10`; do not use a marker larger than `12` to compensate for an invisible connector. Connectors of the same kind within one image must share the same arrow specification.
5. After an orthogonal connector turns, keep a straight segment of at least `24px` or twice the marker width before placing the arrow; if there is not enough space, move the node or change the anchor point instead of letting a large arrow sit tight against the corner.
6. Node scaling, line width, and arrows must be checked together. Do not enlarge only the arrow or thicken only the connector to hide dangling, unconnected, or misrouted lines.

## Arrow and connector routing rules

1. One semantic relation must use a separate `<path>`, `<line>`, or `<polyline>`; do not concatenate multiple edges with multiple `M/m` commands in one `<path>` that has a `marker-end`. Browsers may draw the arrow only on the last subpath of the whole path.
2. Connector start and end points use explicit anchor points on the node boundary (middle of the left, right, top, or bottom edge), and must not stop inside a node, dangle outside the border, or rely on coordinates that merely "look roughly aligned."
3. Main flows should preferably use horizontal or vertical orthogonal paths. Turns happen in the whitespace between nodes; they must not pass through nodes, group titles, connector labels, or unrelated groups.
4. Place arrows only at the target end. A regular main flow uses `markerWidth/markerHeight: 8–10`, a `refX` close to the arrow tip, and `stroke-width: 2.5`; scaled exceptions must still follow the ratios and limits in the previous section, so that arrows neither become invisible nor overpower the nodes.
5. When group backgrounds and connectors are drawn before the nodes in the SVG, the end point should stop outside the border and the marker tip should touch the border; if nodes are drawn before the connectors, the connector must still not extend into the node's text area.
6. Automated checks can only catch structural errors. Before committing, also check at the width the document is actually displayed at: the arrow is visible, it really connects to the target node, and the route matches the data flow or causal relation.

Structural check example:

```bash
python tools/check_svg_arrows.py docs/public/02_PyTorch_Algorithms/example.svg
python tools/check_svg_layout.py
```

`check_svg_layout.py` includes missing `width/height/viewBox`, canvas stretching, and same-page scale anomalies in its checks. Existing issues are recorded in `tools/svg_layout_baseline.json`; after fixing an existing diagram, delete the corresponding baseline entry; do not accept a new regression by updating the baseline.
