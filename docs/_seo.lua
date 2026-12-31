--[[
Search metadata for pages that don't write their own.

- `description`: from the front matter if there, else the page's subtitle when it is a full
  sentence's worth, else its first paragraph, cut at a word before 155 characters.
- ALTS describes pictures drawn by a page's cells, keyed by the end of their address, for the same reason.
- PAGES holds a search title and description for pages whose own title says too little
  out of context. They live here because editing a .qmd with cells discards its frozen output.

Nothing visible on the page changes.
]]

local LIMIT = 155

local PAGES = {
  ["docs/index.qmd"] = { title = "Kiln: creative coding in Python with shaders, sound and agents",
    description = "Kiln is a creative-coding framework for Python on macOS: 2D and 3D drawing, shaders, synths, MIDI and agents. Sketch with agents, or sketch agents." },
  ["docs/gallery.qmd"] = { title = "Creative coding examples in Python",
    description = "Generative art, shader, sound and agent sketches written in Python with Kiln." },
  ["docs/tutorials/index.qmd"] = { title = "Creative coding tutorials in Python",
    description = "Kiln tutorials for creative coding in Python: drawing, 3D, shaders, sound, MIDI, interaction and agents." },
}

local ALTS = {
  ["index_files/figure-html/cell-3-output-2.png"] = "An orange disc on a dark background, drawn where the mouse was moved",
  ["index_files/figure-html/cell-4-output-1.png"] = "Two thousand pale blue dots sinking at different speeds on a dark background",
}

-- What Kiln is, for search engines; on the home page only.
local ABOUT = [[<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "SoftwareSourceCode",
  "name": "Kiln",
  "description": "A creative-coding framework for Python on macOS: 2D and 3D drawing, shaders, synths, MIDI and agents.",
  "url": "https://slegroux.github.io/kiln/",
  "codeRepository": "https://github.com/slegroux/kiln",
  "programmingLanguage": "Python",
  "image": "https://slegroux.github.io/kiln/assets/logo/social-card.png",
  "author": {
    "@type": "Organization",
    "@id": "https://slegroux.github.io/sisyphe/#org",
    "name": "Sisyphe",
    "url": "https://slegroux.github.io/sisyphe/"
  }
}
</script>]]

local function stringify(x) return (pandoc.utils.stringify(x):gsub("%s+", " "):gsub("^ ", ""):gsub(" $", "")) end

local function clip(s)
  if utf8.len(s) <= LIMIT then return s end
  local cut = s:sub(1, utf8.offset(s, LIMIT) - 1)
  -- end on a sentence when a good part of the text fits, otherwise on a word
  local sentence = cut:match("^(.*[%.%?!])%s")
  if sentence and #sentence >= 70 then return sentence end
  return (cut:gsub("%s+%S*$", ""):gsub("[,;:%s]+$", "")) .. "…"
end

local function first_paragraph(blocks)
  for _, b in ipairs(blocks) do
    if b.t == "Para" then
      local s = stringify(b)
      if #s >= 50 and not s:find("^Showcase panel") then return s end
    elseif b.t == "Div" and b.classes and not b.classes:includes("cell") then
      local s = first_paragraph(b.content)
      if s then return s end
    end
  end
end

local function describe(img)
  for src, alt in pairs(ALTS) do
    if img.src == src and #img.caption == 0 then img.attributes.alt = alt; return img end
  end
end

function Pandoc(doc)
  doc = doc:walk({ Image = describe })
  local file = (quarto.doc.input_file or ""):gsub("\\", "/")
  for path, page in pairs(PAGES) do
    if file:sub(-#path - 1) == "/" .. path then
      if page.title then doc.meta.pagetitle = page.title end
      if path == "docs/index.qmd" then quarto.doc.include_text("in-header", ABOUT) end
      doc.meta["description-meta"] = page.description
      return doc
    end
  end
  -- A migration page is searched for as "<framework> in Python". Its name comes from the
  -- page's own title, since other files may not name it (tests/test_mentions.py).
  local from = doc.meta.title and stringify(doc.meta.title):match("^Coming from (.+)$")
  if from then doc.meta.pagetitle = from .. " in Python" end
  if doc.meta.description or doc.meta["description-meta"] then return doc end
  local sub = doc.meta.subtitle and stringify(doc.meta.subtitle) or ""
  local s = #sub >= 50 and sub or first_paragraph(doc.blocks)
  if s then doc.meta["description-meta"] = clip(s) end
  return doc
end
