# Kiln logo

A kiln vault with an ember glowing in its mouth, on a hearth line. The mark is drawn
by [`examples/logo.py`](../../../examples/logo.py), a Kiln sketch.

| File | Use |
| --- | --- |
| `kiln-mark.svg` | The mark alone, square, for light backgrounds. |
| `kiln-mark-navbar.svg` | The mark with a cream dome, for the red docs navbar. |
| `kiln-logo.svg`, `kiln-logo-light.svg` | Mark and wordmark, for light backgrounds (red `#D9432B` dome, `#1A1714` wordmark and hearth). |
| `kiln-logo-dark.svg` | Mark and wordmark, for dark backgrounds (`#FF6B52` dome, cream wordmark and hearth). |
| `favicon.svg`, `favicon-32.png`, `favicon-180.png`, `favicon-512.png` | Simplified mark for small sizes (no glow, larger ember and hearth). 180 is the apple-touch icon. |

## Colours

| Role | Hex |
| --- | --- |
| Dome, light mode (Sisyphe accent) | `#D9432B` |
| Dome, dark mode | `#FF6B52` |
| Ember | `#FFC45C` |
| Cream (hearth and wordmark on dark) | `#F4ECE2` |
| Ink (hearth and wordmark on light) | `#1A1714` |
| Dark preview background | `#121014` |

The mouth of the vault is transparent, so the page background shows through.

## Usage

On GitHub, switch with the colour scheme:

```html
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo/kiln-logo-dark.svg">
  <img alt="Kiln" src="docs/assets/logo/kiln-logo-light.svg" height="96">
</picture>
```

Keep clear space around the logo of at least the width of the hearth's thickness
(about 6% of the mark's height) times two. Don't recolour the ember, and don't set the
wordmark in another font.

## Wordmark and font

The lowercase "kiln" is set in Bricolage Grotesque (SemiBold, wght 650, opsz 96) and
converted to SVG paths, so the SVGs have no font dependency. Bricolage Grotesque is
copyright the Bricolage Grotesque Project Authors (Mathieu Triay), licensed under the
[SIL Open Font License 1.1](https://openfontlicense.org). Source:
<https://github.com/google/fonts/tree/main/ofl/bricolagegrotesque>. The OFL allows
embedding the outlines in a logo; the font itself is not redistributed here.

The mark and wordmark are (c) Sisyphe.

Made by [Sisyphe](https://slegroux.github.io/sisyphe/).
