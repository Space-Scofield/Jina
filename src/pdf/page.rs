//! Step 3: PDF Page Tree traversal, inherited attribute resolution,
//! and page content stream concatenation.

use crate::PdfError;
use crate::arena::PageArena;
use crate::pdf::ObjRef;
use crate::pdf::object::{DictEntry, PdfDoc, PdfObj};

const MAX_PAGE_TREE_DEPTH: u32 = 1024;
const MAX_COLLECTED_PAGES: usize = 1_000_000;

/// Maximum total decoded bytes allowed when concatenating a page's content streams (32 MiB).
pub const MAX_PAGE_CONTENT_BYTES: usize = 32 * 1024 * 1024;

const MAX_CONTENT_STREAMS: usize = 200_000;

/// Resolved `/Resources` sub-dictionaries for a page or Form XObject.
#[derive(Debug, Clone, Copy, Default)]
pub struct PageResources<'a> {
    pub fonts: Option<(&'a [DictEntry<'a>], &'a [u8])>,
    pub xobjects: Option<(&'a [DictEntry<'a>], &'a [u8])>,
    pub ext_gstates: Option<(&'a [DictEntry<'a>], &'a [u8])>,
    pub color_spaces: Option<(&'a [DictEntry<'a>], &'a [u8])>,
    pub shadings: Option<(&'a [DictEntry<'a>], &'a [u8])>,
    pub patterns: Option<(&'a [DictEntry<'a>], &'a [u8])>,
    pub properties: Option<(&'a [DictEntry<'a>], &'a [u8])>,
}

impl<'a> PageResources<'a> {
    /// Parses a `/Resources` dictionary (or indirect reference to one).
    pub fn from_dict<'d>(
        doc: &PdfDoc<'d>,
        res_obj: PdfObj<'a>,
        backing: &'a [u8],
        arena: &'a PageArena,
    ) -> Result<Self, PdfError>
    where
        'd: 'a,
    {
        let resolved = doc.resolve_obj(res_obj, backing, arena)?;
        let entries = match resolved.obj {
            PdfObj::Null => return Ok(Self::default()),
            PdfObj::Dict(entries) => entries,
            _ => return Err(PdfError::InvalidPageTree),
        };

        let fonts = resolve_subdict(doc, entries, resolved.backing, b"Font", arena)?;
        let xobjects = resolve_subdict(doc, entries, resolved.backing, b"XObject", arena)?;
        let ext_gstates = resolve_subdict(doc, entries, resolved.backing, b"ExtGState", arena)?;
        let color_spaces = resolve_subdict(doc, entries, resolved.backing, b"ColorSpace", arena)?;
        let shadings = resolve_subdict(doc, entries, resolved.backing, b"Shading", arena)?;
        let patterns = resolve_subdict(doc, entries, resolved.backing, b"Pattern", arena)?;
        let properties = resolve_subdict(doc, entries, resolved.backing, b"Properties", arena)?;

        Ok(Self {
            fonts,
            xobjects,
            ext_gstates,
            color_spaces,
            shadings,
            patterns,
            properties,
        })
    }

    /// Looks up a font entry by name, returning its raw PDF object and backing buffer.
    #[inline]
    pub fn lookup_font_obj(&self, name: &[u8]) -> Option<(PdfObj<'a>, &'a [u8])> {
        Self::lookup_in(self.fonts, name)
    }

    /// Looks up a font indirect reference by name.
    #[inline]
    pub fn lookup_font(&self, name: &[u8]) -> Option<ObjRef> {
        self.lookup_font_obj(name).and_then(|(obj, _)| obj.as_ref())
    }

    /// Looks up an XObject entry by name, returning its raw PDF object and backing buffer.
    #[inline]
    pub fn lookup_xobject_obj(&self, name: &[u8]) -> Option<(PdfObj<'a>, &'a [u8])> {
        Self::lookup_in(self.xobjects, name)
    }

    /// Looks up an XObject indirect reference by name.
    #[inline]
    pub fn lookup_xobject(&self, name: &[u8]) -> Option<ObjRef> {
        self.lookup_xobject_obj(name)
            .and_then(|(obj, _)| obj.as_ref())
    }

    /// Looks up an `/ExtGState` entry by name.
    #[inline]
    pub fn lookup_ext_gstate_obj(&self, name: &[u8]) -> Option<(PdfObj<'a>, &'a [u8])> {
        Self::lookup_in(self.ext_gstates, name)
    }

    /// Looks up a `/ColorSpace` entry by name.
    #[inline]
    pub fn lookup_color_space_obj(&self, name: &[u8]) -> Option<(PdfObj<'a>, &'a [u8])> {
        Self::lookup_in(self.color_spaces, name)
    }

    /// Looks up a `/Shading` entry by name.
    #[inline]
    pub fn lookup_shading_obj(&self, name: &[u8]) -> Option<(PdfObj<'a>, &'a [u8])> {
        Self::lookup_in(self.shadings, name)
    }

    /// Looks up a `/Pattern` entry by name.
    #[inline]
    pub fn lookup_pattern_obj(&self, name: &[u8]) -> Option<(PdfObj<'a>, &'a [u8])> {
        Self::lookup_in(self.patterns, name)
    }

    /// Looks up a `/Properties` entry by name.
    #[inline]
    pub fn lookup_properties_obj(&self, name: &[u8]) -> Option<(PdfObj<'a>, &'a [u8])> {
        Self::lookup_in(self.properties, name)
    }

    #[inline]
    fn lookup_in(
        subdict: Option<(&'a [DictEntry<'a>], &'a [u8])>,
        name: &[u8],
    ) -> Option<(PdfObj<'a>, &'a [u8])> {
        let (entries, backing) = subdict?;
        let obj = PdfObj::dict_get_raw(entries, backing, name)?;
        Some((obj, backing))
    }
}

/// Resolved metadata and content reference for a single PDF page.
#[derive(Debug, Clone, Copy)]
pub struct PageInfo<'a> {
    pub page_index: u32,
    pub page_ref: ObjRef,
    pub media_box: [f32; 4],
    pub crop_box: [f32; 4],
    pub rotation: u16,
    pub user_unit: f32,
    pub resources: PageResources<'a>,
    pub contents: Option<(PdfObj<'a>, &'a [u8])>,
    pub annots: Option<(PdfObj<'a>, &'a [u8])>,
}

/// Flat single-pass entry describing a leaf PDF page and its inherited page-tree attributes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PageSlot {
    pub page_index: u32,
    pub page_ref: ObjRef,
    pub inherited_media_box: Option<[f32; 4]>,
    pub inherited_crop_box: Option<[f32; 4]>,
    pub inherited_rotation: u16,
    /// Closest ancestor `/Pages` node that defines a non-null `/Resources` entry.
    pub inherited_resources_node: Option<ObjRef>,
    /// True only when root `/Pages` is inline inside `/Catalog` and defines `/Resources`.
    pub fallback_resolve: bool,
}

struct DfsFrame {
    node_num: Option<u32>,
    kids: Vec<ObjRef>,
    next_kid: usize,
    media_box: Option<[f32; 4]>,
    crop_box: Option<[f32; 4]>,
    rotation: u16,
    resources_node: Option<ObjRef>,
    fallback_resolve: bool,
}

#[derive(Clone, Copy, Default)]
struct InheritedState<'a> {
    media_box: Option<[f32; 4]>,
    crop_box: Option<[f32; 4]>,
    rotation: u16,
    resources: Option<PageResources<'a>>,
}

type ResourceDict<'a> = (&'a [DictEntry<'a>], &'a [u8]);

fn resolve_subdict<'d, 'a>(
    doc: &PdfDoc<'d>,
    entries: &'a [DictEntry<'a>],
    backing: &'a [u8],
    key: &[u8],
    arena: &'a PageArena,
) -> Result<Option<ResourceDict<'a>>, PdfError>
where
    'd: 'a,
{
    let Some(raw) = PdfObj::dict_get_raw(entries, backing, key) else {
        return Ok(None);
    };
    let resolved = doc.resolve_obj(raw, backing, arena)?;
    match resolved.obj {
        PdfObj::Null => Ok(None),
        PdfObj::Dict(sub_entries) => Ok(Some((sub_entries, resolved.backing))),
        _ => Err(PdfError::InvalidPageTree),
    }
}

/// Parses and normalizes a PDF rectangle `[llx lly urx ury]` into `[min_x, min_y, max_x, max_y]`.
fn parse_rect<'d, 'a>(
    doc: &PdfDoc<'d>,
    obj: PdfObj<'a>,
    backing: &'a [u8],
    arena: &'a PageArena,
) -> Result<[f32; 4], PdfError>
where
    'd: 'a,
{
    let resolved = doc.resolve_obj(obj, backing, arena)?;
    let arr = resolved.obj.as_array().ok_or(PdfError::InvalidPageTree)?;
    if arr.len() != 4 {
        return Err(PdfError::InvalidPageTree);
    }

    let mut coords = [0.0f32; 4];
    for (dst, &elem) in coords.iter_mut().zip(arr.iter()) {
        let elem_res = doc.resolve_obj(elem, resolved.backing, arena)?;
        let val = elem_res.obj.as_f64().ok_or(PdfError::InvalidPageTree)?;
        if !val.is_finite() {
            return Err(PdfError::InvalidPageTree);
        }
        let f = val as f32;
        if !f.is_finite() {
            return Err(PdfError::InvalidPageTree);
        }
        *dst = f;
    }

    Ok([
        coords[0].min(coords[2]),
        coords[1].min(coords[3]),
        coords[0].max(coords[2]),
        coords[1].max(coords[3]),
    ])
}

/// Normalizes a raw `/Rotate` integer value into `{0, 90, 180, 270}`.
#[inline]
fn normalize_rotation(raw: i64) -> u16 {
    let deg = raw.rem_euclid(360) as u16;
    match deg {
        0 | 90 | 180 | 270 => deg,
        _ => ((deg + 45) / 90 * 90) % 360,
    }
}

fn update_inherited<'d, 'a>(
    doc: &PdfDoc<'d>,
    entries: &'a [DictEntry<'a>],
    backing: &'a [u8],
    arena: &'a PageArena,
    state: &mut InheritedState<'a>,
) -> Result<(), PdfError>
where
    'd: 'a,
{
    if let Some(mb_obj) = PdfObj::dict_get_raw(entries, backing, b"MediaBox") {
        let resolved = doc.resolve_obj(mb_obj, backing, arena)?;
        if !matches!(resolved.obj, PdfObj::Null) {
            state.media_box = Some(parse_rect(doc, resolved.obj, resolved.backing, arena)?);
        }
    }
    if let Some(cb_obj) = PdfObj::dict_get_raw(entries, backing, b"CropBox") {
        let resolved = doc.resolve_obj(cb_obj, backing, arena)?;
        if !matches!(resolved.obj, PdfObj::Null) {
            state.crop_box = Some(parse_rect(doc, resolved.obj, resolved.backing, arena)?);
        }
    }
    if let Some(rot_obj) = PdfObj::dict_get_raw(entries, backing, b"Rotate") {
        let resolved = doc.resolve_obj(rot_obj, backing, arena)?;
        if !matches!(resolved.obj, PdfObj::Null) {
            let raw = resolved.obj.as_int().ok_or(PdfError::InvalidPageTree)?;
            state.rotation = normalize_rotation(raw);
        }
    }
    if let Some(res_obj) = PdfObj::dict_get_raw(entries, backing, b"Resources") {
        let resolved = doc.resolve_obj(res_obj, backing, arena)?;
        if !matches!(resolved.obj, PdfObj::Null) {
            state.resources = Some(PageResources::from_dict(
                doc,
                resolved.obj,
                resolved.backing,
                arena,
            )?);
        }
    }
    Ok(())
}

fn read_node_count<'d, 'a>(
    doc: &PdfDoc<'d>,
    entries: &'a [DictEntry<'a>],
    backing: &'a [u8],
    arena: &'a PageArena,
) -> Result<u32, PdfError>
where
    'd: 'a,
{
    let count_raw =
        PdfObj::dict_get_raw(entries, backing, b"Count").ok_or(PdfError::InvalidPageTree)?;
    let count_res = doc.resolve_obj(count_raw, backing, arena)?;
    let count_i64 = count_res.obj.as_int().ok_or(PdfError::InvalidPageTree)?;
    u32::try_from(count_i64).map_err(|_| PdfError::InvalidPageTree)
}

#[allow(clippy::too_many_arguments)]
fn build_pages_frame<'d, 'a>(
    doc: &PdfDoc<'d>,
    entries: &'a [DictEntry<'a>],
    backing: &'a [u8],
    arena: &'a PageArena,
    node_ref: Option<ObjRef>,
    mut media_box: Option<[f32; 4]>,
    mut crop_box: Option<[f32; 4]>,
    mut rotation: u16,
    mut resources_node: Option<ObjRef>,
    mut fallback_resolve: bool,
) -> Result<DfsFrame, PdfError>
where
    'd: 'a,
{
    if let Some(mb_obj) = PdfObj::dict_get_raw(entries, backing, b"MediaBox") {
        let resolved = doc.resolve_obj(mb_obj, backing, arena)?;
        if !matches!(resolved.obj, PdfObj::Null) {
            media_box = Some(parse_rect(doc, resolved.obj, resolved.backing, arena)?);
        }
    }
    if let Some(cb_obj) = PdfObj::dict_get_raw(entries, backing, b"CropBox") {
        let resolved = doc.resolve_obj(cb_obj, backing, arena)?;
        if !matches!(resolved.obj, PdfObj::Null) {
            crop_box = Some(parse_rect(doc, resolved.obj, resolved.backing, arena)?);
        }
    }
    if let Some(rot_obj) = PdfObj::dict_get_raw(entries, backing, b"Rotate") {
        let resolved = doc.resolve_obj(rot_obj, backing, arena)?;
        if !matches!(resolved.obj, PdfObj::Null) {
            let raw = resolved.obj.as_int().ok_or(PdfError::InvalidPageTree)?;
            rotation = normalize_rotation(raw);
        }
    }
    if let Some(res_obj) = PdfObj::dict_get_raw(entries, backing, b"Resources") {
        let resolved = doc.resolve_obj(res_obj, backing, arena)?;
        if !matches!(resolved.obj, PdfObj::Null) {
            resources_node = node_ref;
            fallback_resolve = node_ref.is_none();
        }
    }

    let kids_raw =
        PdfObj::dict_get_raw(entries, backing, b"Kids").ok_or(PdfError::InvalidPageTree)?;
    let kids_res = doc.resolve_obj(kids_raw, backing, arena)?;
    let kids_arr = kids_res.obj.as_array().ok_or(PdfError::InvalidPageTree)?;
    let mut kids = Vec::with_capacity(kids_arr.len());
    for &item in kids_arr {
        kids.push(item.as_ref().ok_or(PdfError::InvalidPageTree)?);
    }

    Ok(DfsFrame {
        node_num: node_ref.map(|r| r.num),
        kids,
        next_kid: 0,
        media_box,
        crop_box,
        rotation,
        resources_node,
        fallback_resolve,
    })
}

/// Traverses the `/Pages` tree once in `O(N)` time, returning a flat [`PageSlot`] table
/// for `O(1)` per-page resolution on both flat and nested page trees.
pub fn collect_page_table(
    doc: &PdfDoc<'_>,
    arena: &mut PageArena,
) -> Result<Vec<PageSlot>, PdfError> {
    let mut root_visited = [0u32; MAX_PAGE_TREE_DEPTH as usize];
    let mut root_visited_len = 0usize;

    let (root_frame, root_count) = {
        let cat = doc.catalog(arena)?;
        let cat_entries = cat.obj.as_dict().ok_or(PdfError::InvalidPageTree)?;
        let pages_raw = PdfObj::dict_get_raw(cat_entries, cat.backing, b"Pages")
            .ok_or(PdfError::InvalidPageTree)?;

        let mut cur_obj = pages_raw;
        let mut cur_backing = cat.backing;
        let mut root_ref: Option<ObjRef> = None;
        let mut ref_hops = 0u32;
        while let PdfObj::Ref(r) = cur_obj {
            ref_hops += 1;
            if ref_hops > MAX_PAGE_TREE_DEPTH {
                return Err(PdfError::RecursionLimitExceeded);
            }
            if root_visited[..root_visited_len].contains(&r.num)
                || root_visited_len >= root_visited.len()
            {
                return Err(PdfError::InvalidPageTree);
            }
            root_visited[root_visited_len] = r.num;
            root_visited_len += 1;
            root_ref = Some(r);
            let res = doc.resolve_ref(r, arena)?;
            cur_obj = res.obj;
            cur_backing = res.backing;
        }

        let entries = cur_obj.as_dict().ok_or(PdfError::InvalidPageTree)?;
        let ty_raw =
            PdfObj::dict_get_raw(entries, cur_backing, b"Type").ok_or(PdfError::InvalidPageTree)?;
        let ty_res = doc.resolve_obj(ty_raw, cur_backing, arena)?;
        if ty_res.obj.as_name(ty_res.backing) != Some(b"Pages") {
            return Err(PdfError::InvalidPageTree);
        }

        let count = read_node_count(doc, entries, cur_backing, arena)?;
        let frame = build_pages_frame(
            doc,
            entries,
            cur_backing,
            arena,
            root_ref,
            None,
            None,
            0,
            None,
            false,
        )?;
        (frame, count)
    };

    let mut slots = Vec::with_capacity((root_count as usize).min(MAX_COLLECTED_PAGES));
    let mut stack = Vec::with_capacity(MAX_PAGE_TREE_DEPTH as usize);
    stack.push(root_frame);

    while let Some(top) = stack.last_mut() {
        if top.next_kid >= top.kids.len() {
            stack.pop();
            continue;
        }
        let kid_ref = top.kids[top.next_kid];
        top.next_kid += 1;
        let media_box = top.media_box;
        let crop_box = top.crop_box;
        let rotation = top.rotation;
        let resources_node = top.resources_node;
        let fallback_resolve = top.fallback_resolve;

        if root_visited[..root_visited_len].contains(&kid_ref.num)
            || stack.iter().any(|f| f.node_num == Some(kid_ref.num))
        {
            return Err(PdfError::InvalidPageTree);
        }

        if arena.used() > arena.capacity() / 2 {
            arena.reset();
        }

        let stack_len = stack.len();
        let next_frame = {
            let kid_res = doc.resolve_ref(kid_ref, arena)?;
            let kid_entries = kid_res.obj.as_dict().ok_or(PdfError::InvalidPageTree)?;
            let ty_raw = PdfObj::dict_get_raw(kid_entries, kid_res.backing, b"Type")
                .ok_or(PdfError::InvalidPageTree)?;
            let ty_res = doc.resolve_obj(ty_raw, kid_res.backing, arena)?;
            let ty_name = ty_res
                .obj
                .as_name(ty_res.backing)
                .ok_or(PdfError::InvalidPageTree)?;

            match ty_name {
                b"Page" => None,
                b"Pages" => {
                    if stack_len >= MAX_PAGE_TREE_DEPTH as usize {
                        return Err(PdfError::InvalidPageTree);
                    }
                    Some(build_pages_frame(
                        doc,
                        kid_entries,
                        kid_res.backing,
                        arena,
                        Some(kid_ref),
                        media_box,
                        crop_box,
                        rotation,
                        resources_node,
                        fallback_resolve,
                    )?)
                }
                _ => return Err(PdfError::InvalidPageTree),
            }
        };

        if let Some(frame) = next_frame {
            stack.push(frame);
        } else {
            if slots.len() >= MAX_COLLECTED_PAGES {
                return Err(PdfError::InvalidPageTree);
            }
            let page_index = slots.len() as u32;
            slots.push(PageSlot {
                page_index,
                page_ref: kid_ref,
                inherited_media_box: media_box,
                inherited_crop_box: crop_box,
                inherited_rotation: rotation,
                inherited_resources_node: resources_node,
                fallback_resolve,
            });
        }
    }

    Ok(slots)
}

fn read_user_unit<'d, 'a>(
    doc: &PdfDoc<'d>,
    entries: &'a [DictEntry<'a>],
    backing: &'a [u8],
    arena: &'a PageArena,
) -> f32
where
    'd: 'a,
{
    let Some(raw) = PdfObj::dict_get_raw(entries, backing, b"UserUnit") else {
        return 1.0;
    };
    let Ok(res) = doc.resolve_obj(raw, backing, arena) else {
        return 1.0;
    };
    let Some(v) = res.obj.as_f64() else {
        return 1.0;
    };
    if v.is_finite() && v > 0.0 {
        (v as f32).clamp(1.0, 75_000.0)
    } else {
        1.0
    }
}

/// Resolves a single [`PageSlot`] into [`PageInfo`] in `O(1)` indirect object lookups.
pub fn resolve_page_slot<'d, 'a>(
    doc: &PdfDoc<'d>,
    slot: &PageSlot,
    arena: &'a PageArena,
) -> Result<PageInfo<'a>, PdfError>
where
    'd: 'a,
{
    if slot.fallback_resolve {
        return resolve_page(doc, slot.page_index, arena);
    }

    let kid_res = doc.resolve_ref(slot.page_ref, arena)?;
    let kid_entries = kid_res.obj.as_dict().ok_or(PdfError::InvalidPageTree)?;

    let mut inherited = InheritedState {
        media_box: slot.inherited_media_box,
        crop_box: slot.inherited_crop_box,
        rotation: slot.inherited_rotation,
        resources: None,
    };
    update_inherited(doc, kid_entries, kid_res.backing, arena, &mut inherited)?;

    if inherited.resources.is_none()
        && let Some(res_node_ref) = slot.inherited_resources_node
    {
        let res_node_res = doc.resolve_ref(res_node_ref, arena)?;
        let res_node_entries = res_node_res
            .obj
            .as_dict()
            .ok_or(PdfError::InvalidPageTree)?;
        if let Some(res_obj) =
            PdfObj::dict_get_raw(res_node_entries, res_node_res.backing, b"Resources")
        {
            inherited.resources = Some(PageResources::from_dict(
                doc,
                res_obj,
                res_node_res.backing,
                arena,
            )?);
        }
    }

    let media_box = inherited.media_box.ok_or(PdfError::InvalidPageTree)?;
    let crop_box = inherited.crop_box.unwrap_or(media_box);
    let user_unit = read_user_unit(doc, kid_entries, kid_res.backing, arena);
    let resources = inherited.resources.unwrap_or_default();
    let contents = PdfObj::dict_get_raw(kid_entries, kid_res.backing, b"Contents")
        .map(|obj| (obj, kid_res.backing));
    let annots = PdfObj::dict_get_raw(kid_entries, kid_res.backing, b"Annots")
        .map(|obj| (obj, kid_res.backing));

    Ok(PageInfo {
        page_index: slot.page_index,
        page_ref: slot.page_ref,
        media_box,
        crop_box,
        rotation: inherited.rotation,
        user_unit,
        resources,
        contents,
        annots,
    })
}

/// Resolves zero-based `page_index` by walking the `/Pages` tree with `O(log N)` `/Count` subtree skipping.
pub fn resolve_page<'d, 'a>(
    doc: &PdfDoc<'d>,
    page_index: u32,
    arena: &'a PageArena,
) -> Result<PageInfo<'a>, PdfError>
where
    'd: 'a,
{
    let cat = doc.catalog(arena)?;
    let cat_entries = cat.obj.as_dict().ok_or(PdfError::InvalidPageTree)?;
    let pages_raw = PdfObj::dict_get_raw(cat_entries, cat.backing, b"Pages")
        .ok_or(PdfError::InvalidPageTree)?;

    let mut visited = Vec::with_capacity(64);

    let mut cur_obj = pages_raw;
    let mut cur_backing = cat.backing;
    let mut ref_hops = 0u32;
    while let PdfObj::Ref(r) = cur_obj {
        ref_hops += 1;
        if ref_hops > MAX_PAGE_TREE_DEPTH {
            return Err(PdfError::RecursionLimitExceeded);
        }
        if visited.contains(&r.num) || visited.len() >= MAX_PAGE_TREE_DEPTH as usize {
            return Err(PdfError::InvalidPageTree);
        }
        visited.push(r.num);
        let res = doc.resolve_ref(r, arena)?;
        cur_obj = res.obj;
        cur_backing = res.backing;
    }

    let mut remaining = page_index;
    let mut inherited = InheritedState::default();
    let mut depth = 0u32;

    loop {
        if depth >= MAX_PAGE_TREE_DEPTH {
            return Err(PdfError::InvalidPageTree);
        }

        let entries = cur_obj.as_dict().ok_or(PdfError::InvalidPageTree)?;

        if depth == 0 {
            let ty_raw = PdfObj::dict_get_raw(entries, cur_backing, b"Type")
                .ok_or(PdfError::InvalidPageTree)?;
            let ty_res = doc.resolve_obj(ty_raw, cur_backing, arena)?;
            if ty_res.obj.as_name(ty_res.backing) != Some(b"Pages") {
                return Err(PdfError::InvalidPageTree);
            }
        }

        update_inherited(doc, entries, cur_backing, arena, &mut inherited)?;

        let count = read_node_count(doc, entries, cur_backing, arena)?;
        if depth == 0 && page_index >= count {
            return Err(PdfError::PageOutOfRange);
        }

        let kids_raw =
            PdfObj::dict_get_raw(entries, cur_backing, b"Kids").ok_or(PdfError::InvalidPageTree)?;
        let kids_res = doc.resolve_obj(kids_raw, cur_backing, arena)?;
        let kids = kids_res.obj.as_array().ok_or(PdfError::InvalidPageTree)?;

        let mut descended = false;
        for &kid_item in kids {
            let kid_ref = kid_item.as_ref().ok_or(PdfError::InvalidPageTree)?;
            if visited.contains(&kid_ref.num) {
                return Err(PdfError::InvalidPageTree);
            }

            let kid_res = doc.resolve_ref(kid_ref, arena)?;
            let kid_entries = kid_res.obj.as_dict().ok_or(PdfError::InvalidPageTree)?;

            let ty_raw = PdfObj::dict_get_raw(kid_entries, kid_res.backing, b"Type")
                .ok_or(PdfError::InvalidPageTree)?;
            let ty_res = doc.resolve_obj(ty_raw, kid_res.backing, arena)?;
            let ty_name = ty_res
                .obj
                .as_name(ty_res.backing)
                .ok_or(PdfError::InvalidPageTree)?;

            match ty_name {
                b"Pages" => {
                    let kid_count = read_node_count(doc, kid_entries, kid_res.backing, arena)?;
                    if remaining >= kid_count {
                        remaining -= kid_count;
                    } else {
                        if visited.len() >= MAX_PAGE_TREE_DEPTH as usize {
                            return Err(PdfError::InvalidPageTree);
                        }
                        visited.push(kid_ref.num);
                        cur_obj = kid_res.obj;
                        cur_backing = kid_res.backing;
                        depth += 1;
                        descended = true;
                        break;
                    }
                }
                b"Page" => {
                    if remaining == 0 {
                        update_inherited(doc, kid_entries, kid_res.backing, arena, &mut inherited)?;
                        let media_box = inherited.media_box.ok_or(PdfError::InvalidPageTree)?;
                        let crop_box = inherited.crop_box.unwrap_or(media_box);
                        let user_unit = read_user_unit(doc, kid_entries, kid_res.backing, arena);
                        let resources = inherited.resources.unwrap_or_default();
                        let contents =
                            PdfObj::dict_get_raw(kid_entries, kid_res.backing, b"Contents")
                                .map(|obj| (obj, kid_res.backing));
                        let annots = PdfObj::dict_get_raw(kid_entries, kid_res.backing, b"Annots")
                            .map(|obj| (obj, kid_res.backing));

                        return Ok(PageInfo {
                            page_index,
                            page_ref: kid_ref,
                            media_box,
                            crop_box,
                            rotation: inherited.rotation,
                            user_unit,
                            resources,
                            contents,
                            annots,
                        });
                    }
                    remaining -= 1;
                }
                _ => return Err(PdfError::InvalidPageTree),
            }
        }

        if !descended {
            return Err(PdfError::PageOutOfRange);
        }
    }
}

/// Iterates over a page's `/Contents` stream(s) in order, caching repeated indirect stream refs.
pub fn for_each_page_content<'d, 'a, F>(
    doc: &PdfDoc<'d>,
    page: &PageInfo<'a>,
    arena: &'a PageArena,
    mut f: F,
) -> Result<(), PdfError>
where
    'd: 'a,
    F: FnMut(&[u8]) -> Result<(), PdfError>,
{
    let Some((obj, backing)) = page.contents else {
        return Ok(());
    };

    let resolved = doc.resolve_obj(obj, backing, arena)?;
    match resolved.obj {
        PdfObj::Null => Ok(()),
        PdfObj::Stream(stm) => {
            let chunk = doc.decode_stream(stm, resolved.backing, arena, MAX_PAGE_CONTENT_BYTES)?;
            if !chunk.is_empty() {
                f(&chunk)?;
            }
            Ok(())
        }
        PdfObj::Array(arr) => {
            if arr.len() > MAX_CONTENT_STREAMS {
                return Err(PdfError::InvalidPageTree);
            }
            let mut cache: [Option<(ObjRef, Vec<u8>)>; 4] = [None, None, None, None];
            let mut next_slot = 0usize;
            for &elem in arr {
                if let PdfObj::Ref(r) = elem
                    && let Some(Some((_, bytes))) = cache
                        .iter()
                        .find(|slot| slot.as_ref().map(|s| s.0) == Some(r))
                {
                    if !bytes.is_empty() {
                        f(bytes)?;
                    }
                    continue;
                }
                let elem_res = doc.resolve_obj(elem, resolved.backing, arena)?;
                match elem_res.obj {
                    PdfObj::Null => {}
                    PdfObj::Stream(stm) => {
                        let chunk = doc.decode_stream(
                            stm,
                            elem_res.backing,
                            arena,
                            MAX_PAGE_CONTENT_BYTES,
                        )?;
                        if let PdfObj::Ref(r) = elem
                            && chunk.len() <= 8 * 1024 * 1024
                        {
                            if !chunk.is_empty() {
                                f(&chunk)?;
                            }
                            cache[next_slot] = Some((r, chunk));
                            next_slot = (next_slot + 1) & 3;
                        } else if !chunk.is_empty() {
                            f(&chunk)?;
                        }
                    }
                    _ => return Err(PdfError::InvalidPageTree),
                }
            }
            Ok(())
        }
        _ => Err(PdfError::InvalidPageTree),
    }
}

/// Decodes and concatenates a page's `/Contents` stream(s), inserting `\n` between non-empty chunks.
pub fn decode_page_contents<'d, 'a>(
    doc: &PdfDoc<'d>,
    page: &PageInfo<'a>,
    arena: &'a PageArena,
) -> Result<Vec<u8>, PdfError>
where
    'd: 'a,
{
    let Some((obj, backing)) = page.contents else {
        return Ok(Vec::new());
    };

    let resolved = doc.resolve_obj(obj, backing, arena)?;
    match resolved.obj {
        PdfObj::Null => Ok(Vec::new()),
        PdfObj::Stream(stm) => {
            doc.decode_stream(stm, resolved.backing, arena, MAX_PAGE_CONTENT_BYTES)
        }
        PdfObj::Array(arr) => {
            if arr.len() > MAX_CONTENT_STREAMS {
                return Err(PdfError::InvalidPageTree);
            }
            let mut out = Vec::new();
            for &elem in arr {
                let elem_res = doc.resolve_obj(elem, resolved.backing, arena)?;
                match elem_res.obj {
                    PdfObj::Null => {}
                    PdfObj::Stream(stm) => {
                        let budget = MAX_PAGE_CONTENT_BYTES - out.len();
                        let chunk = doc.decode_stream(stm, elem_res.backing, arena, budget)?;
                        if !chunk.is_empty() {
                            if out.is_empty() {
                                out = chunk;
                            } else {
                                if out.len() + 1 + chunk.len() > MAX_PAGE_CONTENT_BYTES {
                                    return Err(PdfError::OutputLimitExceeded);
                                }
                                out.push(b'\n');
                                out.extend_from_slice(&chunk);
                            }
                        }
                    }
                    _ => return Err(PdfError::InvalidPageTree),
                }
            }
            Ok(out)
        }
        _ => Err(PdfError::InvalidPageTree),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdf::XRefTable;

    fn push_xref_entry(buf: &mut Vec<u8>, field1: u64, generation: u16, kind: char) {
        let row = format!("{field1:010} {generation:05} {kind} \n");
        debug_assert_eq!(row.len(), 20);
        buf.extend_from_slice(row.as_bytes());
    }

    fn build_traditional_pdf(objects: &[(u32, u16, &[u8])], root_num: u32) -> Vec<u8> {
        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.7\n");

        let max_num = objects.iter().map(|&(n, _, _)| n).max().unwrap_or(0);
        let mut offsets = vec![None; (max_num as usize) + 1];

        for &(num, generation, body) in objects {
            offsets[num as usize] = Some((pdf.len() as u64, generation));
            pdf.extend_from_slice(format!("{num} {generation} obj\n").as_bytes());
            pdf.extend_from_slice(body);
            pdf.extend_from_slice(b"\nendobj\n");
        }

        let xref_off = pdf.len();
        let size = max_num + 1;
        pdf.extend_from_slice(format!("xref\n0 {size}\n").as_bytes());
        push_xref_entry(&mut pdf, 0, 65535, 'f');
        for slot in &offsets[1..] {
            match *slot {
                Some((off, generation)) => push_xref_entry(&mut pdf, off, generation, 'n'),
                None => push_xref_entry(&mut pdf, 0, 0, 'f'),
            }
        }

        pdf.extend_from_slice(
            format!(
                "trailer\n<< /Size {size} /Root {root_num} 0 R >>\nstartxref\n{xref_off}\n%%EOF\n"
            )
            .as_bytes(),
        );
        pdf
    }

    fn zlib_compress_stored(raw: &[u8]) -> Vec<u8> {
        assert!(raw.len() <= u16::MAX as usize);
        let mut out = Vec::new();
        out.extend_from_slice(&[0x78, 0x01]);
        out.push(0x01);
        let len = raw.len() as u16;
        let nlen = !len;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&nlen.to_le_bytes());
        out.extend_from_slice(raw);
        let mut s1: u32 = 1;
        let mut s2: u32 = 0;
        for &b in raw {
            s1 = (s1 + u32::from(b)) % 65521;
            s2 = (s2 + s1) % 65521;
        }
        let adler = (s2 << 16) | s1;
        out.extend_from_slice(&adler.to_be_bytes());
        out
    }

    fn make_flate_stream(raw: &[u8]) -> Vec<u8> {
        let compressed = zlib_compress_stored(raw);
        let mut out = format!(
            "<< /Length {} /Filter /FlateDecode >>\nstream\n",
            compressed.len()
        )
        .into_bytes();
        out.extend_from_slice(&compressed);
        out.extend_from_slice(b"\nendstream");
        out
    }

    fn make_raw_stream(raw: &[u8]) -> Vec<u8> {
        let mut out = format!("<< /Length {} >>\nstream\n", raw.len()).into_bytes();
        out.extend_from_slice(raw);
        out.extend_from_slice(b"\nendstream");
        out
    }

    #[test]
    fn test_multilevel_page_tree_and_inherited_attributes() {
        // Object layout:
        // 1: Catalog -> 2 0 R
        // 2: Root /Pages (/Count 4, /Kids [3 0 R 4 0 R], /MediaBox [0 0 612 792], /Rotate -90, /Resources << /Font 10 0 R /XObject 11 0 R >>)
        // 3: Intermediate /Pages (/Count 2, /Kids [5 0 R 6 0 R])
        // 4: Intermediate /Pages (/Count 2, /Kids [7 0 R 8 0 R], /Rotate 450, /CropBox [10 20 500 700])
        // 5: Page 0 (inherits MediaBox, CropBox=MediaBox, Rotate=270, Resources from root)
        // 6: Page 1 (overrides CropBox [0 0 300 400], overrides Resources << /Font 12 0 R >>)
        // 7: Page 2 (inherits Rotate=90 and CropBox from 4, MediaBox from root)
        // 8: Page 3 (inverted MediaBox [612 792 0 0], inherits CropBox from 4)
        // 9: Font dict 1, 10: /Font dict, 11: /XObject dict, 12: overridden /Font dict, 13: Form XObject
        let pdf = build_traditional_pdf(
            &[
                (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>"),
                (
                    2,
                    0,
                    b"<< /Type /Pages /Count 4 /Kids [3 0 R 4 0 R] /MediaBox [0 0 612 792] /Rotate -90 /Resources << /Font 10 0 R /XObject 11 0 R >> >>",
                ),
                (3, 0, b"<< /Type /Pages /Count 2 /Kids [5 0 R 6 0 R] >>"),
                (
                    4,
                    0,
                    b"<< /Type /Pages /Count 2 /Kids [7 0 R 8 0 R] /Rotate 450 /CropBox [10 20 500 700] >>",
                ),
                (5, 0, b"<< /Type /Page /Parent 3 0 R >>"),
                (
                    6,
                    0,
                    b"<< /Type /Page /Parent 3 0 R /CropBox [0 0 300 400] /Resources << /Font 12 0 R >> >>",
                ),
                (7, 0, b"<< /Type /Page /Parent 4 0 R >>"),
                (
                    8,
                    0,
                    b"<< /Type /Page /Parent 4 0 R /MediaBox [612 792 0 0] >>",
                ),
                (9, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"),
                (10, 0, b"<< /F1 9 0 R >>"),
                (11, 0, b"<< /Im1 13 0 R >>"),
                (12, 0, b"<< /F2 9 0 R >>"),
                (13, 0, b"<< /Type /XObject /Subtype /Form >>"),
            ],
            1,
        );

        let xref = XRefTable::parse(&pdf).unwrap();
        let arena = PageArena::new(64 * 1024).unwrap();
        let doc = PdfDoc::new(&pdf, &xref);

        let p0 = resolve_page(&doc, 0, &arena).unwrap();
        assert_eq!(p0.page_index, 0);
        assert_eq!(
            p0.page_ref,
            ObjRef {
                num: 5,
                generation: 0
            }
        );
        assert_eq!(p0.media_box, [0.0, 0.0, 612.0, 792.0]);
        assert_eq!(p0.crop_box, [0.0, 0.0, 612.0, 792.0]);
        assert_eq!(p0.rotation, 270);
        assert_eq!(
            p0.resources.lookup_font(b"F1"),
            Some(ObjRef {
                num: 9,
                generation: 0
            })
        );
        assert_eq!(
            p0.resources.lookup_xobject(b"Im1"),
            Some(ObjRef {
                num: 13,
                generation: 0
            })
        );

        let p1 = resolve_page(&doc, 1, &arena).unwrap();
        assert_eq!(p1.page_index, 1);
        assert_eq!(
            p1.page_ref,
            ObjRef {
                num: 6,
                generation: 0
            }
        );
        assert_eq!(p1.media_box, [0.0, 0.0, 612.0, 792.0]);
        assert_eq!(p1.crop_box, [0.0, 0.0, 300.0, 400.0]);
        assert_eq!(p1.rotation, 270);
        // Overridden /Resources replaces ancestor /Resources cleanly.
        assert_eq!(p1.resources.lookup_font(b"F1"), None);
        assert_eq!(p1.resources.lookup_xobject(b"Im1"), None);
        assert_eq!(
            p1.resources.lookup_font(b"F2"),
            Some(ObjRef {
                num: 9,
                generation: 0
            })
        );

        let p2 = resolve_page(&doc, 2, &arena).unwrap();
        assert_eq!(p2.page_index, 2);
        assert_eq!(
            p2.page_ref,
            ObjRef {
                num: 7,
                generation: 0
            }
        );
        assert_eq!(p2.media_box, [0.0, 0.0, 612.0, 792.0]);
        assert_eq!(p2.crop_box, [10.0, 20.0, 500.0, 700.0]);
        assert_eq!(p2.rotation, 90);
        assert_eq!(
            p2.resources.lookup_font(b"F1"),
            Some(ObjRef {
                num: 9,
                generation: 0
            })
        );

        let p3 = resolve_page(&doc, 3, &arena).unwrap();
        assert_eq!(p3.page_index, 3);
        assert_eq!(
            p3.page_ref,
            ObjRef {
                num: 8,
                generation: 0
            }
        );
        assert_eq!(p3.media_box, [0.0, 0.0, 612.0, 792.0]);
        assert_eq!(p3.crop_box, [10.0, 20.0, 500.0, 700.0]);
        assert_eq!(p3.rotation, 90);

        assert_eq!(
            resolve_page(&doc, 4, &arena).unwrap_err(),
            PdfError::PageOutOfRange
        );
    }

    #[test]
    fn test_decode_page_contents_single_array_and_absent() {
        let s1 = make_raw_stream(b"q 1 0 0 1 0 0 cm Q");
        let s2 = make_flate_stream(b"BT /F1 12 Tf");
        let s3 = make_flate_stream(b"(Hello) Tj ET");

        let pdf = build_traditional_pdf(
            &[
                (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>"),
                (
                    2,
                    0,
                    b"<< /Type /Pages /Count 3 /Kids [3 0 R 4 0 R 5 0 R] /MediaBox [0 0 612 792] >>",
                ),
                (3, 0, b"<< /Type /Page /Parent 2 0 R /Contents 6 0 R >>"),
                (4, 0, b"<< /Type /Page /Parent 2 0 R /Contents [7 0 R 8 0 R] >>"),
                (5, 0, b"<< /Type /Page /Parent 2 0 R >>"),
                (6, 0, &s1),
                (7, 0, &s2),
                (8, 0, &s3),
            ],
            1,
        );

        let xref = XRefTable::parse(&pdf).unwrap();
        let arena = PageArena::new(64 * 1024).unwrap();
        let doc = PdfDoc::new(&pdf, &xref);

        let p0 = resolve_page(&doc, 0, &arena).unwrap();
        assert_eq!(
            decode_page_contents(&doc, &p0, &arena).unwrap(),
            b"q 1 0 0 1 0 0 cm Q"
        );

        let p1 = resolve_page(&doc, 1, &arena).unwrap();
        assert_eq!(
            decode_page_contents(&doc, &p1, &arena).unwrap(),
            b"BT /F1 12 Tf\n(Hello) Tj ET"
        );

        let p2 = resolve_page(&doc, 2, &arena).unwrap();
        assert!(decode_page_contents(&doc, &p2, &arena).unwrap().is_empty());
    }

    #[test]
    fn test_page_tree_cycle_detection() {
        let pdf = build_traditional_pdf(
            &[
                (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>"),
                (
                    2,
                    0,
                    b"<< /Type /Pages /Count 2 /Kids [3 0 R] /MediaBox [0 0 612 792] >>",
                ),
                (3, 0, b"<< /Type /Pages /Count 2 /Kids [2 0 R] >>"),
            ],
            1,
        );

        let xref = XRefTable::parse(&pdf).unwrap();
        let arena = PageArena::new(64 * 1024).unwrap();
        let doc = PdfDoc::new(&pdf, &xref);

        assert_eq!(
            resolve_page(&doc, 0, &arena).unwrap_err(),
            PdfError::InvalidPageTree
        );
    }

    #[test]
    fn test_inverted_mediabox_normalization() {
        let pdf = build_traditional_pdf(
            &[
                (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>"),
                (2, 0, b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>"),
                (
                    3,
                    0,
                    b"<< /Type /Page /Parent 2 0 R /MediaBox [612 792 0 0] >>",
                ),
            ],
            1,
        );

        let xref = XRefTable::parse(&pdf).unwrap();
        let arena = PageArena::new(64 * 1024).unwrap();
        let doc = PdfDoc::new(&pdf, &xref);

        let page = resolve_page(&doc, 0, &arena).unwrap();
        assert_eq!(page.media_box, [0.0, 0.0, 612.0, 792.0]);
        assert_eq!(page.crop_box, [0.0, 0.0, 612.0, 792.0]);
    }

    #[test]
    fn test_collect_page_table_multilevel_parity() {
        let pdf = build_traditional_pdf(
            &[
                (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>"),
                (
                    2,
                    0,
                    b"<< /Type /Pages /Count 4 /Kids [3 0 R 4 0 R] /MediaBox [0 0 612 792] /Rotate -90 /Resources << /Font 10 0 R /XObject 11 0 R >> >>",
                ),
                (3, 0, b"<< /Type /Pages /Count 2 /Kids [5 0 R 6 0 R] >>"),
                (
                    4,
                    0,
                    b"<< /Type /Pages /Count 2 /Kids [7 0 R 8 0 R] /Rotate 450 /CropBox [10 20 500 700] >>",
                ),
                (5, 0, b"<< /Type /Page /Parent 3 0 R >>"),
                (
                    6,
                    0,
                    b"<< /Type /Page /Parent 3 0 R /CropBox [0 0 300 400] /Resources << /Font 12 0 R >> >>",
                ),
                (7, 0, b"<< /Type /Page /Parent 4 0 R >>"),
                (
                    8,
                    0,
                    b"<< /Type /Page /Parent 4 0 R /MediaBox [612 792 0 0] >>",
                ),
                (9, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"),
                (10, 0, b"<< /F1 9 0 R >>"),
                (11, 0, b"<< /Im1 13 0 R >>"),
                (12, 0, b"<< /F2 9 0 R >>"),
                (13, 0, b"<< /Type /XObject /Subtype /Form >>"),
            ],
            1,
        );

        let xref = XRefTable::parse(&pdf).unwrap();
        let mut arena = PageArena::new(64 * 1024).unwrap();
        let doc = PdfDoc::new(&pdf, &xref);

        let table = collect_page_table(&doc, &mut arena).unwrap();
        assert_eq!(table.len(), 4);
        for (i, slot) in table.iter().enumerate() {
            arena.reset();
            let expected = resolve_page(&doc, i as u32, &arena).unwrap();
            let actual = resolve_page_slot(&doc, slot, &arena).unwrap();
            assert_eq!(actual.page_index, expected.page_index);
            assert_eq!(actual.page_ref, expected.page_ref);
            assert_eq!(actual.media_box, expected.media_box);
            assert_eq!(actual.crop_box, expected.crop_box);
            assert_eq!(actual.rotation, expected.rotation);
            assert_eq!(
                actual.resources.lookup_font(b"F1"),
                expected.resources.lookup_font(b"F1")
            );
            assert_eq!(
                actual.resources.lookup_font(b"F2"),
                expected.resources.lookup_font(b"F2")
            );
            assert_eq!(
                actual.resources.lookup_xobject(b"Im1"),
                expected.resources.lookup_xobject(b"Im1")
            );
        }
    }

    #[test]
    fn test_collect_page_table_flat_200_pages_and_cycle() {
        let mut objs: Vec<(u32, u16, Vec<u8>)> = Vec::with_capacity(202);
        objs.push((1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()));
        let mut kids = String::new();
        for i in 0..200u32 {
            let num = 3 + i;
            if !kids.is_empty() {
                kids.push(' ');
            }
            kids.push_str(&format!("{num} 0 R"));
        }
        objs.push((
            2,
            0,
            format!("<< /Type /Pages /Count 200 /Kids [{kids}] /MediaBox [0 0 600 800] >>")
                .into_bytes(),
        ));
        for i in 0..200u32 {
            objs.push((3 + i, 0, b"<< /Type /Page /Parent 2 0 R >>".to_vec()));
        }
        let refs: Vec<(u32, u16, &[u8])> = objs
            .iter()
            .map(|(n, g, b)| (*n, *g, b.as_slice()))
            .collect();
        let pdf = build_traditional_pdf(&refs, 1);

        let xref = XRefTable::parse(&pdf).unwrap();
        let mut arena = PageArena::new(64 * 1024).unwrap();
        let doc = PdfDoc::new(&pdf, &xref);

        let table = collect_page_table(&doc, &mut arena).unwrap();
        assert_eq!(table.len(), 200);
        for idx in [0usize, 1, 99, 199] {
            arena.reset();
            let actual = resolve_page_slot(&doc, &table[idx], &arena).unwrap();
            assert_eq!(actual.page_index, idx as u32);
            assert_eq!(actual.page_ref.num, 3 + idx as u32);
            assert_eq!(actual.media_box, [0.0, 0.0, 600.0, 800.0]);
        }

        let cyclic = build_traditional_pdf(
            &[
                (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>"),
                (
                    2,
                    0,
                    b"<< /Type /Pages /Count 2 /Kids [3 0 R] /MediaBox [0 0 612 792] >>",
                ),
                (3, 0, b"<< /Type /Pages /Count 2 /Kids [2 0 R] >>"),
            ],
            1,
        );
        let c_xref = XRefTable::parse(&cyclic).unwrap();
        let c_doc = PdfDoc::new(&cyclic, &c_xref);
        arena.reset();
        assert_eq!(
            collect_page_table(&c_doc, &mut arena).unwrap_err(),
            PdfError::InvalidPageTree
        );
    }

    #[test]
    fn test_patterns_properties_and_annots_resolution() {
        let pdf = build_traditional_pdf(
            &[
                (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>"),
                (
                    2,
                    0,
                    b"<< /Type /Pages /Count 1 /Kids [3 0 R] /MediaBox [0 0 612 792] >>",
                ),
                (
                    3,
                    0,
                    b"<< /Type /Page /Parent 2 0 R /Resources << /Pattern << /P1 4 0 R >> /Properties << /MC0 5 0 R >> >> /Annots [6 0 R] >>",
                ),
                (4, 0, b"<< /Type /Pattern /PatternType 1 >>"),
                (5, 0, b"<< /Type /OCG /Name (Layer1) >>"),
                (6, 0, b"<< /Type /Annot /Subtype /Highlight >>"),
            ],
            1,
        );

        let xref = XRefTable::parse(&pdf).unwrap();
        let mut arena = PageArena::new(64 * 1024).unwrap();
        let doc = PdfDoc::new(&pdf, &xref);

        let page = resolve_page(&doc, 0, &arena).unwrap();
        assert_eq!(
            page.resources
                .lookup_pattern_obj(b"P1")
                .and_then(|(o, _)| o.as_ref()),
            Some(ObjRef {
                num: 4,
                generation: 0
            })
        );
        assert_eq!(
            page.resources
                .lookup_properties_obj(b"MC0")
                .and_then(|(o, _)| o.as_ref()),
            Some(ObjRef {
                num: 5,
                generation: 0
            })
        );
        assert!(page.annots.is_some());

        let table = collect_page_table(&doc, &mut arena).unwrap();
        arena.reset();
        let slot_page = resolve_page_slot(&doc, &table[0], &arena).unwrap();
        assert!(slot_page.annots.is_some());
        assert!(slot_page.resources.lookup_pattern_obj(b"P1").is_some());
        assert!(slot_page.resources.lookup_properties_obj(b"MC0").is_some());
    }
}
