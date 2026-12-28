--[[
Search metadata for pages that don't write their own.

- `description`: from the front matter if there, else the page's subtitle when it is a full
  sentence's worth, else its first paragraph, cut at a word before 155 characters.
- PAGES holds a search title and description for pages whose own title says too little
  out of context. They live here because editing a .qmd with cells discards its frozen output.

Nothing visible on the page changes.
]]

local LIMIT = 155

local PAGES = {
  ["docs/index.qmd"] = { title = "Kiln: creative coding in Python with shaders, sound and agents",
    description = "Kiln is a creative-coding framework for Python on macOS: 2D and 3D drawing, shaders, synths, MIDI and agents. A home for p5.js and openFrameworks sketches." },
  ["docs/p5js-to-kiln.qmd"] = { title = "p5.js in Python: moving your sketches",
    description = "Why you might move a p5.js sketch to Python, and how each p5.js habit maps to Kiln, a creative-coding framework for macOS." },
  ["docs/of-to-kiln.qmd"] = { title = "openFrameworks in Python",
    description = "Every openFrameworks name that Kiln implements in Python, and where Kiln does things differently." },
  ["docs/gallery.qmd"] = { title = "Creative coding examples in Python",
    description = "Generative art, shader, sound and agent sketches written in Python with Kiln." },
  ["docs/tutorials/index.qmd"] = { title = "Creative coding tutorials in Python",
    description = "Kiln tutorials for creative coding in Python: drawing, 3D, shaders, sound, MIDI, interaction and agents." },
}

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

function Pandoc(doc)
  local file = (quarto.doc.input_file or ""):gsub("\\", "/")
  for path, page in pairs(PAGES) do
    if file:sub(-#path - 1) == "/" .. path then
      if page.title then doc.meta.pagetitle = page.title end
      doc.meta["description-meta"] = page.description
      return doc
    end
  end
  if doc.meta.description or doc.meta["description-meta"] then return nil end
  local sub = doc.meta.subtitle and stringify(doc.meta.subtitle) or ""
  local s = #sub >= 50 and sub or first_paragraph(doc.blocks)
  if s then doc.meta["description-meta"] = clip(s) end
  return doc
end
