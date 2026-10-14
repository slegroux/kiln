--[[
The gallery's tiles, built from the cards in docs/gallery.qmd.

Runs on every page and does nothing on a page without a `.gallery-card`. On the gallery
it works on the rendered output, frozen or not, so the page's code never runs again for it:

- every card is tagged with the filters it falls under (`data-tags`): its theme, the `##`
  heading it sits under (agents, sound, graphics, interaction), plus `sound` when its video
  has sound and `remixes` when it is a remix;
- each card gets a row of badges under its title: Sound, Remix (the card's own
  `[Remix]{.remix-badge}` moves into the row) and GUI (the card is marked `.gui` in the .qmd: its example builds a `kiln.Gui`);
- each video loads nothing until it is on screen (`preload="none"`, the poster first) and
  keeps its controls and sound; `assets/gallery.js` makes it a muted, looping tile and plays it;
- the filter buttons go just before the first theme, and the page loads assets/gallery.js.

The cards' text, credits and links stay in the .qmd: assets/gallery.js shows them in the
lightbox, and without JavaScript the page reads as the cards did.
]]

local function has_class(el, name)
  return el.classes ~= nil and el.classes:includes(name)
end

local function is_card(block)
  return block.t == "Div" and has_class(block, "gallery-card")
end

-- The opening <video ...> tag rewritten for a tile: no autoplay, nothing loaded before it
-- is on screen, looping, inline. It keeps its controls, and a video with sound stays
-- unmuted, so the card still plays (with its sound) without JavaScript or <dialog>;
-- assets/gallery.js strips the controls and mutes it when it builds the tile.
-- Returns the tag and whether the video has sound.
local function tile_video(tag)
  local sound = not tag:find("%smuted[%s=>]")
  tag = tag:gsub('%s+autoplay=""', ""):gsub("%s+autoplay(%f[%s>])", "%1")
  tag = tag:gsub('%s+preload="[^"]*"', "")
  local add = ' preload="none"'
  if not tag:find("%scontrols[%s=>]") then add = add .. " controls" end
  for _, attr in ipairs({ "loop", "playsinline" }) do
    if not tag:find("%s" .. attr .. "[%s=>]") then add = add .. " " .. attr end
  end
  if sound then add = add .. " data-sound" end
  if tag:find('%sclass="') then
    tag = tag:gsub('%sclass="', ' class="gallery-video ', 1)
  else
    add = ' class="gallery-video"' .. add
  end
  return tag:gsub("^<video", "<video" .. add, 1), sound
end

-- Rewrites the card's video (or finds its picture) and marks the cell that holds it as the
-- tile's media. Returns whether the video has sound.
local function tile_media(card)
  local sound = false
  local content = card.content
  for i, block in ipairs(content) do
    if block.t == "Div" and has_class(block, "cell") then
      local media = false
      block = pandoc.walk_block(block, {
        RawBlock = function(raw)
          if raw.format ~= "html" or not raw.text:find("<video", 1, true) then return end
          media = true
          raw.text = raw.text:gsub("<video[^>]*>", function(tag)
            local new, has_sound = tile_video(tag)
            sound = sound or has_sound
            return new
          end)
          return raw
        end,
        Image = function() media = true end,
      })
      if media then block.classes:insert("gallery-media") end
      content[i] = block
    end
  end
  card.content = content
  return sound
end

local function badge(text, class)
  return pandoc.Span({ pandoc.Str(text) }, pandoc.Attr("", { "gallery-badge", class }))
end

-- Tags a card, rewrites its media and gives it its badge row.
local function make_tile(card, theme)
  local remix = has_class(card, "remix")
  local sound = tile_media(card)
  local gui = has_class(card, "gui") -- declared in the .qmd; tests/test_docs_gallery.py checks it

  local tags = { theme }
  if sound and theme ~= "sound" then table.insert(tags, "sound") end
  if remix then table.insert(tags, "remixes") end
  card.attributes["data-tags"] = table.concat(tags, " ")

  -- The card's own [Remix]{.remix-badge} paragraph moves into the badge row.
  local kept = pandoc.Blocks({})
  for _, block in ipairs(card.content) do
    local only_badge = block.t == "Para" and #block.content == 1 and block.content[1].t == "Span"
      and has_class(block.content[1], "remix-badge")
    if not only_badge then kept:insert(block) end
  end
  card.content = kept

  local badges = {}
  if sound then table.insert(badges, badge("Sound", "gallery-badge-sound")) end
  if remix then table.insert(badges, badge("Remix", "remix-badge")) end
  if gui then table.insert(badges, badge("GUI", "gallery-badge-gui")) end
  if #badges > 0 then
    local inlines = {}
    for i, b in ipairs(badges) do
      if i > 1 then table.insert(inlines, pandoc.Space()) end
      table.insert(inlines, b)
    end
    local row = pandoc.Div({ pandoc.Plain(inlines) }, pandoc.Attr("", { "gallery-badges" }))
    -- Right after the title, which stays first so the card is still its section.
    kept:insert(#kept > 0 and kept[1].t == "Header" and 2 or 1, row)
    card.content = kept
  end
  return card, tags
end

local function filter_bar(themes, counts)
  local html = { -- .column-page-right: the bar takes the table of contents' room, and Quarto lays the page
    -- out on its column grid, which the theme sections then span too (gallery.scss).
    '<div class="gallery-filters column-page-right" role="group" aria-label="Show scenes about">' }
  local function button(key, label, pressed)
    table.insert(html, string.format(
      '<button type="button" class="gallery-filter" data-filter="%s" aria-pressed="%s">%s'
        .. ' <span class="gallery-filter-count">%d</span></button>',
      key, pressed and "true" or "false", label, counts[key] or 0))
  end
  button("all", "All", true)
  for _, theme in ipairs(themes) do button(theme.key, theme.label, false) end
  if (counts.remixes or 0) > 0 then button("remixes", "Remixes", false) end
  table.insert(html, "</div>")
  table.insert(html, '<p class="gallery-status visually-hidden" aria-live="polite"></p>')
  return pandoc.RawBlock("html", table.concat(html, "\n"))
end

function Pandoc(doc)
  local blocks = doc.blocks
  if not blocks:find_if(is_card) then return nil end

  local themes, counts = {}, { all = 0 }
  local first_theme, header = nil, nil
  for i, block in ipairs(blocks) do
    if block.t == "Header" and block.level <= 2 then
      header = block.level == 2 and i or nil
    elseif is_card(block) and header then
      local h = blocks[header]
      if not has_class(h, "gallery-theme") then
        h.classes:insert("gallery-theme")
        blocks[header] = h
        table.insert(themes, { key = h.identifier, label = pandoc.utils.stringify(h.content) })
        first_theme = first_theme or header
      end
      local tile, tags = make_tile(block, h.identifier)
      blocks[i] = tile
      counts.all = counts.all + 1
      for _, tag in ipairs(tags) do counts[tag] = (counts[tag] or 0) + 1 end
    end
  end
  if first_theme then blocks:insert(first_theme, filter_bar(themes, counts)) end
  doc.blocks = blocks

  -- The tile layout applies from the first paint when scripts run, so the page never
  -- shows the long cards first; without JavaScript it stays as written.
  quarto.doc.include_text("in-header",
    "<script>document.documentElement.classList.add('kiln-gallery-js')</script>")
  -- If the script cannot load, the cards stay as written (their text and controls shown).
  quarto.doc.include_text("after-body", '<script src="assets/gallery.js" '
    .. 'onerror="document.documentElement.classList.remove(\'kiln-gallery-js\')"></script>')
  return doc
end
