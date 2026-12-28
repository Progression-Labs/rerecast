//! A region round an obstacle is one contour with the obstacle's hole in it, and the polygon mesh
//! leaves the obstacle out.

use glam::{UVec3, Vec2, Vec3A};
use rerecast::{AreaType, BuildContoursFlags, HeightfieldBuilder, RegionId, TriMesh};

/// The polygons (corners in metres) of a 10 m floor with `boxes` (from, to) 2 m high on it, at
/// 0.1 m cells, nothing eroded.
fn polygons(boxes: &[(Vec2, Vec2)]) -> Vec<Vec<Vec2>> {
    let mut mesh = TriMesh::default();
    let mut top = |from: Vec2, to: Vec2, y: f32| {
        let first = mesh.vertices.len() as u32;
        mesh.vertices.extend([
            Vec3A::new(from.x, y, from.y),
            Vec3A::new(from.x, y, to.y),
            Vec3A::new(to.x, y, to.y),
            Vec3A::new(to.x, y, from.y),
        ]);
        mesh.indices.push(UVec3::new(first, first + 1, first + 2));
        mesh.indices.push(UVec3::new(first, first + 2, first + 3));
    };
    top(Vec2::ZERO, Vec2::splat(10.0), 0.0);
    // Low lids too, so there is no room under the boxes' tops.
    for &(from, to) in boxes {
        top(from, to, 1.0);
        top(from, to, 2.0);
    }
    mesh.area_types = vec![AreaType::NOT_WALKABLE; mesh.indices.len()];
    mesh.mark_walkable_triangles(0.7);
    let mut aabb = mesh.compute_aabb().unwrap();
    aabb.max.y += 2.0;
    let mut field = HeightfieldBuilder {
        aabb,
        cell_size: 0.1,
        cell_height: 0.05,
    }
    .build()
    .unwrap();
    field.rasterize_triangles(&mesh, 7).unwrap();
    field.filter_walkable_low_height_spans(35);
    let mut compact = field.into_compact(35, 7).unwrap();
    compact.build_distance_field();
    compact.build_regions(0, 9, 400).unwrap();
    let contours = compact.build_contours(1.3, 0, BuildContoursFlags::default());
    let mesh = contours.into_polygon_mesh(6).unwrap();
    let nvp = mesh.max_vertices_per_polygon as usize;
    (mesh.regions.iter().enumerate())
        .filter(|(_, region)| **region != RegionId::NONE)
        .map(|(i, _)| {
            mesh.polygons[i * nvp..(i + 1) * nvp]
                .iter()
                .take_while(|v| **v != rerecast::PolygonNavmesh::NO_INDEX)
                .map(|v| mesh.vertices[*v as usize])
                .filter(|v| v.y < 10)
                .map(|v| Vec2::new(v.x as f32, v.z as f32) * mesh.cell_size)
                .collect()
        })
        .collect()
}

/// How many polygons cover `at`.
fn covers(polygons: &[Vec<Vec2>], at: Vec2) -> usize {
    let inside = |p: &&Vec<Vec2>| {
        let mut sides = (0..p.len()).map(|i| (p[(i + 1) % p.len()] - p[i]).perp_dot(at - p[i]));
        p.len() >= 3 && (sides.clone().all(|s| s > 0.0) || sides.all(|s| s < 0.0))
    };
    polygons.iter().filter(inside).count()
}

#[test]
fn the_mesh_goes_round_what_stands_on_the_floor() {
    let v = Vec2::new;
    for boxes in [
        vec![(v(4.5, 4.5), v(5.4, 5.2))],
        // By the floor's side: one region goes all round it.
        vec![(v(8.6, 7.0), v(9.5, 7.7))],
        vec![(v(8.6, 7.0), v(9.5, 7.7)), (v(8.6, 3.0), v(9.5, 3.7))],
        vec![
            (v(2.0, 2.0), v(2.9, 2.7)),
            (v(2.0, 6.0), v(2.9, 6.7)),
            (v(6.5, 3.0), v(7.4, 3.7)),
            (v(3.4, 2.1), v(4.0, 2.6)),
        ],
    ] {
        let polygons = polygons(&boxes);
        for i in 0..100 {
            for j in 0..100 {
                let at = v(i as f32 * 0.1 + 0.053, j as f32 * 0.1 + 0.047);
                // Within two cells of an edge the simplified outline may be on either side.
                let near = |grow: f32| {
                    (boxes.iter())
                        .any(|(a, b)| at.cmpgt(*a - grow).all() && at.cmplt(*b + grow).all())
                };
                if near(-0.2) {
                    assert_eq!(covers(&polygons, at), 0, "{at} is in a box of {boxes:?}");
                } else if !near(0.2)
                    && at.cmpgt(Vec2::splat(0.2)).all()
                    && at.cmplt(Vec2::splat(9.8)).all()
                {
                    assert!(
                        covers(&polygons, at) <= 1,
                        "{at} is covered twice, {boxes:?}"
                    );
                }
            }
        }
        // What is walkable is still covered (a point on an edge between two counts for neither).
        let floor = (0..2500)
            .map(|i| v((i % 50) as f32 * 0.2 + 0.053, (i / 50) as f32 * 0.2 + 0.047))
            .filter(|at| {
                !(boxes.iter()).any(|(a, b)| at.cmpgt(*a - 0.2).all() && at.cmplt(*b + 0.2).all())
            });
        let (all, covered) = floor.fold((0, 0), |(all, covered), at| {
            (all + 1, covered + covers(&polygons, at).min(1))
        });
        assert!(
            covered * 100 >= all * 97,
            "{covered} of {all} covered, {boxes:?}"
        );
    }
}
