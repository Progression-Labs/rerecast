//! The tops of what is named are of the area it is given, though a step leads onto them.

use glam::{UVec3, Vec3A};
use rerecast::{AreaType, BuildContoursFlags, Heightfield, HeightfieldBuilder, TriMesh};

const AVOID: AreaType = AreaType(1);

/// A closed box, wound outward.
fn cuboid(min: [f32; 3], max: [f32; 3]) -> TriMesh {
    let corner = |i: usize| {
        let of = |axis: usize| if i >> axis & 1 == 0 { min } else { max }[axis];
        Vec3A::new(of(0), of(1), of(2))
    };
    let faces = [
        [0, 4, 6, 2],
        [1, 3, 7, 5],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 2, 3, 1],
        [4, 5, 7, 6],
    ];
    let mut mesh = TriMesh {
        vertices: (0..8).map(corner).collect(),
        ..Default::default()
    };
    for [a, b, c, d] in faces {
        mesh.indices
            .extend([UVec3::new(a, b, c), UVec3::new(a, c, d)]);
    }
    mesh.area_types = vec![AreaType::NOT_WALKABLE; mesh.indices.len()];
    mesh
}

/// The area over the middle of a bench 0.3 m high that stands on a floor, and over the floor beside
/// it, where the bench is of `area`; and every area the polygon mesh has.
fn areas(area: AreaType, radius: u16) -> ([Option<AreaType>; 2], Vec<AreaType>) {
    let bench = cuboid([1.0, 0.0, 1.0], [2.0, 0.3, 3.0]);
    let mut all = cuboid([0.0, -0.5, 0.0], [4.0, 0.0, 4.0]);
    all.extend(bench.clone());
    all.mark_walkable_triangles(0.7);
    let mut aabb = all.compute_aabb().unwrap();
    aabb.max.y += 2.0;
    let field = |mesh: &TriMesh| -> Heightfield {
        let mut field = HeightfieldBuilder {
            aabb,
            cell_size: 0.1,
            cell_height: 0.05,
        }
        .build()
        .unwrap();
        field.rasterize_triangles(mesh, 8).unwrap();
        field
    };
    let mut whole = field(&all);
    whole.filter_low_hanging_walkable_obstacles(8);
    whole.filter_walkable_low_height_spans(35);
    whole.mark_surface(&field(&bench), area);
    let mut compact = whole.into_compact(35, 8).unwrap();
    compact.erode_walkable_area(radius);
    let at = |x: usize, z: usize| {
        let cell = &compact.cells[x + z * compact.width as usize];
        (cell.count() > 0).then(|| compact.areas[cell.index() as usize])
    };
    let read = [at(15, 20), at(24, 20)].map(|a| a.filter(AreaType::is_walkable));
    compact.build_distance_field();
    compact.build_regions(0, 9, 400).unwrap();
    let mesh = (compact.build_contours(1.3, 0, BuildContoursFlags::default()))
        .into_polygon_mesh(6)
        .unwrap();
    let mut had = mesh.areas.clone();
    had.sort_by_key(|a| a.0);
    had.dedup();
    (read, had)
}

#[test]
fn a_low_thing_is_of_the_area_it_is_given() {
    let floor = AreaType::DEFAULT_WALKABLE;
    assert_eq!(areas(floor, 0), ([Some(floor); 2], vec![floor]));
    assert_eq!(
        areas(AVOID, 0),
        ([Some(AVOID), Some(floor)], vec![AVOID, floor])
    );
    let none = AreaType::NOT_WALKABLE;
    assert_eq!(areas(none, 0), ([None, Some(floor)], vec![floor]));
    // A body keeps its own width from it, as from a wall.
    assert_eq!(areas(none, 5), ([None, None], vec![floor]));
    assert_eq!(areas(AVOID, 5).0, [Some(AVOID), Some(floor)]);
}
