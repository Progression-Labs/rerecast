//! Merges the holes of a region into its outline (Recast's `mergeRegionHoles`), so each region has
//! one contour that a polygon mesh can be built from. Left apart, a hole's contour is triangulated on
//! its own and the outline's as if there were none: the mesh covers the obstacle inside it.

use alloc::{vec, vec::Vec};

use glam::{U16Vec3, Vec3Swizzles};

use crate::{
    Contour, RegionId,
    math::{next, prev},
    poly_mesh::{intersect, left, left_on, vequal},
};

/// Merges every hole in `contours` into the outline of its region. A hole is wound the other way
/// round than an outline. One that cannot be joined to its outline is left out.
pub(crate) fn merge_holes(contours: &mut Vec<Contour>, max_region: RegionId) {
    if contours.iter().all(|c| doubled_area(c) >= 0) {
        return;
    }
    let mut outlines = vec![None; max_region.bits() as usize + 1];
    let mut holes: Vec<Vec<Contour>> = vec![Vec::new(); outlines.len()];
    let mut merged: Vec<Contour> = Vec::with_capacity(contours.len());
    for contour in contours.drain(..) {
        let region = contour.region.bits() as usize;
        if doubled_area(&contour) < 0 {
            holes[region].push(contour);
        } else {
            if outlines[region].is_none() {
                outlines[region] = Some(merged.len());
            } else {
                #[cfg(feature = "tracing")]
                tracing::error!("Multiple outlines for region {region}");
            }
            merged.push(contour);
        }
    }
    for (region, holes) in holes.into_iter().enumerate() {
        if holes.is_empty() {
            continue;
        }
        if let Some(outline) = outlines[region] {
            merge_region_holes(&mut merged[outline], holes);
        } else {
            // The region does not have an outline.
            // This can happen if the contour becomes self-overlapping because of
            // too aggressive simplification settings.
            #[cfg(feature = "tracing")]
            tracing::error!(
                "Bad outline for region {region}, contour simplification is likely too aggressive"
            );
        }
    }
    *contours = merged;
}

/// Twice the signed area of the contour on the xz-plane: positive for an outline.
fn doubled_area(contour: &Contour) -> i64 {
    let verts = &contour.vertices;
    let n = verts.len();
    (0..n)
        .map(|i| {
            let (a, b) = (verts[i].0, verts[prev(i, n)].0);
            a.x as i64 * b.z as i64 - b.x as i64 * a.z as i64
        })
        .sum()
}

/// The index of the leftmost (then lowest) vertex of a contour.
fn leftmost(contour: &Contour) -> usize {
    (0..contour.vertices.len())
        .min_by_key(|&i| (contour.vertices[i].0.x, contour.vertices[i].0.z))
        .unwrap_or(0)
}

fn merge_region_holes(outline: &mut Contour, mut holes: Vec<Contour>) {
    // Holes are merged from left to right.
    holes.sort_by_key(|hole| {
        let at = hole.vertices[leftmost(hole)].0;
        (at.x, at.z)
    });
    for i in 0..holes.len() {
        let n = holes[i].vertices.len();
        let first = leftmost(&holes[i]);
        let found = (0..n).map(|k| (first + k) % n).find_map(|vertex| {
            let corner = holes[i].vertices[vertex].0;
            // The corner must be in the cone described by 3 consecutive vertices of the outline.
            let mut diagonals: Vec<(i32, usize)> = (0..outline.vertices.len())
                .filter(|&j| in_cone(j, &outline.vertices, corner))
                .map(|j| {
                    let d = outline.vertices[j].0.as_ivec3() - corner.as_ivec3();
                    (d.xz().length_squared(), j)
                })
                .collect();
            // The shortest one that crosses neither the outline nor the holes still to merge.
            diagonals.sort_unstable();
            diagonals
                .into_iter()
                .map(|(_, j)| j)
                .find(|&j| {
                    let from = outline.vertices[j].0;
                    !crosses(from, corner, Some(j), &outline.vertices)
                        && !holes[i..]
                            .iter()
                            .any(|hole| crosses(from, corner, None, &hole.vertices))
                })
                .map(|j| (j, vertex))
        });
        let Some((from, to)) = found else {
            #[cfg(feature = "tracing")]
            tracing::warn!(
                "Failed to find merge points for a hole of {:?}",
                outline.region
            );
            continue;
        };
        // Round the outline from the diagonal and back to it, then round the hole.
        let around = |verts: &[(U16Vec3, u32)], start: usize| -> Vec<(U16Vec3, u32)> {
            (0..=verts.len())
                .map(|k| verts[(start + k) % verts.len()])
                .collect()
        };
        let mut merged = around(&outline.vertices, from);
        merged.extend(around(&holes[i].vertices, to));
        outline.vertices = merged;
    }
}

/// Whether `p` lies in the cone inside the polygon at vertex `i`.
fn in_cone(i: usize, verts: &[(U16Vec3, u32)], p: U16Vec3) -> bool {
    let n = verts.len();
    let at = verts[i].0;
    let after = verts[next(i, n)].0;
    let before = verts[prev(i, n)].0;
    // If the vertex is convex.
    if left_on(before, at, after) {
        left(at, p, before) && left(p, at, after)
    } else {
        !(left_on(at, p, after) && left_on(p, at, before))
    }
}

/// Whether the segment crosses an edge of the contour, other than those at vertex `skip`.
fn crosses(from: U16Vec3, to: U16Vec3, skip: Option<usize>, verts: &[(U16Vec3, u32)]) -> bool {
    let n = verts.len();
    (0..n).any(|k| {
        let k1 = next(k, n);
        if skip == Some(k) || skip == Some(k1) {
            return false;
        }
        let (a, b) = (verts[k].0, verts[k1].0);
        if vequal(from, a) || vequal(to, a) || vequal(from, b) || vequal(to, b) {
            return false;
        }
        intersect(from, to, a, b)
    })
}
