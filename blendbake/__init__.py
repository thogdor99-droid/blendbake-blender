from pathlib import Path
from contextlib import contextmanager
import os
import tempfile

import bpy
import gpu
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from gpu_extras.batch import batch_for_shader
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, CollectionProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty

NAME = "BlendBake"
TAG = "blendbake_role"
_draw_handle = None
_cage_cache = {}
_projection_cache = {}


def redraw_views(self=None, context=None):
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


class BB_HighSource(bpy.types.PropertyGroup):
    mesh: PointerProperty(name="High-poly", type=bpy.types.Object,
                          poll=lambda self, obj: obj.type == 'MESH')


class BB_Settings(bpy.types.PropertyGroup):
    high_sources: CollectionProperty(type=BB_HighSource)
    cage_style: EnumProperty(name="Cage Style", items=[
        ('WIRE', "Wire", "Draw the cage edges"),
        ('SURFACE', "Surface", "Tint the visible cage surface to reveal protruding geometry")],
        default='WIRE', update=redraw_views)
    highlight_outside: BoolProperty(name="Highlight Outside Cage", default=False, update=redraw_views,
        description="Show protruding parts of visible high-poly meshes in red using the nearest cage surface")
    transparency: FloatProperty(name="Transparency", subtype='PERCENTAGE', min=0, max=100,
                                default=60, update=redraw_views)
    size: EnumProperty(name="Resolution", items=[("2048", "2K", "2048 square"), ("4096", "4K", "4096 square")], default="2048")
    bake_device: EnumProperty(name="Bake Device", items=[
        ("SCENE", "Scene", "Use the current Cycles device"),
        ("CPU", "CPU", "Bake using the CPU"),
        ("GPU", "GPU", "Bake using an available Cycles GPU")], default="SCENE")
    low_target: PointerProperty(name="Low-poly", type=bpy.types.Object,
                                poll=lambda self, obj: obj.type == "MESH",
                                description="Optional fixed bake target. Select the high-poly sources in the viewport or Outliner")
    flip_x: BoolProperty(name="X")
    flip_y: BoolProperty(name="Y")
    flip_z: BoolProperty(name="Z")
    output_dir: StringProperty(name='PNG Folder', subtype='DIR_PATH', description='Leave empty to pack the map only')
    extrusion: FloatProperty(name="Cage Extrusion", subtype="DISTANCE", default=0.01, min=0.0, precision=5, update=redraw_views)
    fit_minimum: FloatProperty(name="Minimum Fit", subtype='PERCENTAGE', default=1.5, min=0, max=100,
        description="Minimum Auto Fit extrusion as a percentage of the low-poly mesh's largest local dimension")
    preview_cage: BoolProperty(name="Preview Cage", default=False, options={'SKIP_SAVE'},
                               description="Show the extrusion around the low-poly mesh in the viewport",
                               update=redraw_views)
    preview_bake_errors: BoolProperty(name="Preview Bake Errors", default=False, options={'SKIP_SAVE'},
        description="Sample the bake projection on the low-poly mesh. Red marks misses and orange marks back-face hits",
        update=redraw_views)


# Blender exposes the active object but does not order selected_objects by click.
# Remember the first mesh separately for each view layer.
_first_mesh = {}
_selection_owner = object()


def targets(context):
    layer = context.view_layer
    if not layer or context.mode != "OBJECT":
        return None, []
    key = (context.scene.session_uid, layer.as_pointer())
    selected = [obj for obj in layer.objects if obj.type == 'MESH' and obj.select_get(view_layer=layer)]
    settings = getattr(context.scene, 'blendbake', None)
    pinned = settings.low_target if settings else None
    if settings and settings.high_sources:
        if not pinned or layer.objects.get(pinned.name) != pinned:
            return None, []
        return pinned, list(dict.fromkeys(item.mesh for item in settings.high_sources
                           if item.mesh and item.mesh != pinned and layer.objects.get(item.mesh.name) == item.mesh))
    if pinned:
        if layer.objects.get(pinned.name) != pinned:
            return None, []
        return pinned, [obj for obj in selected if obj != pinned]
    active = layer.objects.active
    if not selected or active not in selected:
        _first_mesh.pop(key, None)
        return None, []
    if len(selected) == 1:
        _first_mesh[key] = selected[0].session_uid
        return selected[0], []
    first = _first_mesh.get(key)
    low = next((obj for obj in selected if obj.session_uid == first), None)
    if low is None and len(selected) == 2:
        low = next(obj for obj in selected if obj != active)
        _first_mesh[key] = low.session_uid
    if low is None:
        return None, []
    return low, [obj for obj in selected if obj != low]


def observe_selection():
    if getattr(bpy.context, "window", None) and getattr(bpy.context, "view_layer", None):
        targets(bpy.context)


def subscribe_selection():
    bpy.msgbus.subscribe_rna(key=(bpy.types.LayerObjects, "active"),
                             owner=_selection_owner, args=(), notify=observe_selection)


@persistent
def reset_selection(_):
    _first_mesh.clear()
    _cage_cache.clear()
    _projection_cache.clear()
    subscribe_selection()


def cage_components(mesh):
    vertices = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    normals = np.empty_like(vertices)
    mesh.vertices.foreach_get("co", vertices.ravel())
    mesh.vertices.foreach_get("normal", normals.ravel())
    corners = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corners)
    counts = np.empty(len(mesh.polygons), dtype=np.int32)
    smooth = np.empty(len(counts), dtype=np.bool_)
    flat_normals = np.empty((len(counts), 3), dtype=np.float32)
    mesh.polygons.foreach_get("loop_total", counts)
    mesh.polygons.foreach_get("use_smooth", smooth)
    mesh.polygons.foreach_get("normal", flat_normals.ravel())
    directions = np.repeat(flat_normals, counts, axis=0)
    smooth_corners = np.repeat(smooth, counts)
    directions[smooth_corners] = normals[corners[smooth_corners]]
    starts = np.arange(len(corners), dtype=np.int32)
    ends = starts + 1
    last = counts.cumsum() - 1
    ends[last] -= counts
    return vertices[corners], directions, np.column_stack((starts, ends))


def cage_lines(mesh, distance):
    positions, directions, edges = cage_components(mesh)
    return positions + distance * directions, edges


def mesh_triangles(mesh, indices):
    mesh.calc_loop_triangles()
    triangles = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
    mesh.loop_triangles.foreach_get(indices, triangles.ravel())
    return triangles


def cage_tree(positions, triangles):
    tree = BVHTree.FromPolygons(positions, triangles, all_triangles=True)
    tolerance = max(1e-8, float(np.ptp(positions, axis=0).max()) * 1e-6)
    return tree, tolerance


def mesh_points(mesh, transform):
    points = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    mesh.vertices.foreach_get("co", points.ravel())
    matrix = np.asarray(transform)
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def cage_offset(tree, point):
    nearest, normal, _, _ = tree.find_nearest(point)
    return normal.dot(point - nearest) if nearest is not None else 0.0


def fit_cage(mesh, sources, current, minimum_percent):
    positions, directions, _ = cage_components(mesh)
    triangles = mesh_triangles(mesh, "loops")
    surface_points = [points[tris] for points, tris in sources if len(tris)]
    if not len(triangles) or not surface_points:
        return None
    faces = np.concatenate(surface_points)
    samples = np.unique(np.concatenate((faces.reshape(-1, 3),
                                        faces.mean(axis=1),
                                        ((faces + np.roll(faces, 1, axis=1)) * 0.5).reshape(-1, 3))), axis=0)
    probes = tuple(map(Vector, samples[np.linspace(0, len(samples) - 1, min(512, len(samples)), dtype=int)]))
    full_samples = None

    def outside_count(distance, points):
        tree, tolerance = cage_tree(positions + distance * directions, triangles)
        return sum(cage_offset(tree, point) > tolerance for point in points)

    def verify(distance):
        nonlocal full_samples
        if full_samples is None:
            full_samples = tuple(map(Vector, samples))
        tree, tolerance = cage_tree(positions + distance * directions, triangles)
        return all(cage_offset(tree, point) <= tolerance for point in full_samples)

    def covers(distance):
        return not outside_count(distance, probes) and verify(distance)

    scale = max(float(np.ptp(positions, axis=0).max()), 1e-6)
    minimum = float(np.float32(scale * minimum_percent / 100))
    precision = scale / 65536

    def refine(lower, upper):
        while upper - lower > precision:
            middle = float(np.float32((lower + upper) / 2))
            if covers(middle):
                upper = middle
            else:
                lower = middle
        return upper, 0, len(samples)

    count = outside_count(minimum, probes)
    if not count and verify(minimum):
        return minimum, 0, len(samples)

    # Coverage can be nonmonotonic. Scan upward with fine steps near the
    # low-poly, then revisit the most promising intervals at a finer spacing.
    lower = minimum
    step = scale / 512
    limit = max(minimum + scale * 16, current)
    candidates = [(count, minimum, step)]
    while lower < limit:
        upper = float(np.float32(min(lower + step, limit)))
        if upper <= lower:
            break
        count = outside_count(upper, probes)
        if not count and verify(upper):
            return refine(lower, upper)
        candidates.append((count, upper, step))
        lower = upper
        step *= 1.25

    distances = {minimum, max(minimum, current)}
    for _, center, width in sorted(candidates)[:3]:
        for distance in np.linspace(max(minimum, center - width), min(limit, center + width * 1.25), 9):
            distance = float(np.float32(distance))
            distances.add(distance)

    # Rank the small set of finalists with denser samples and count the
    # remaining points on the best candidate and current setting only.
    detail = tuple(map(Vector, samples[np.linspace(0, len(samples) - 1, min(8192, len(samples)), dtype=int)]))
    ranked = sorted((outside_count(distance, detail), distance) for distance in distances)
    for count, distance in sorted(ranked, key=lambda entry: entry[1]):
        if not count and verify(distance):
            lower = max((other for other in distances if other < distance), default=minimum)
            return refine(lower, distance)
    if full_samples is None:
        full_samples = tuple(map(Vector, samples))
    finalists = {ranked[0][1], max(minimum, current)}
    count, distance = min((outside_count(distance, full_samples), distance) for distance in finalists)
    return distance, count, len(samples)


def outside_geometry(mesh, transform, cage, tolerance):
    # Sample the signed offset on the evaluated high mesh. Clip mixed triangles
    # at the zero crossing so the overlay follows the intersection within a face.
    points = mesh_points(mesh, transform)
    distances = np.fromiter((cage_offset(cage, point) - tolerance for point in points),
                            dtype=np.float64, count=len(points))
    triangles = mesh_triangles(mesh, "vertices")
    outside = distances[triangles] > 0
    complete = triangles[outside.all(axis=1)]
    clipped = []
    for triangle in triangles[outside.any(axis=1) & ~outside.all(axis=1)]:
        polygon = []
        previous = triangle[-1]
        for current in triangle:
            a, b = distances[previous], distances[current]
            if (a > 0) != (b > 0):
                polygon.append(points[previous] + (a / (a - b)) * (points[current] - points[previous]))
            if b > 0:
                polygon.append(points[current])
            previous = current
        for j in range(1, len(polygon) - 1):
            clipped.extend((polygon[0], polygon[j], polygon[j + 1]))
    return np.concatenate((points[complete].reshape(-1, 3), np.asarray(clipped).reshape(-1, 3))).astype(np.float32)


@persistent
def invalidate_cage(scene, depsgraph):
    if (_cage_cache or _projection_cache) and any(u.is_updated_geometry for u in depsgraph.updates):
        _cage_cache.clear()
        _projection_cache.clear()


def projection_samples(mesh, matrix):
    positions, normals, _ = cage_components(mesh)
    triangles = mesh_triangles(mesh, "loops")
    # Sample more densely on low-poly meshes. Dense meshes already have small triangles.
    steps = 4 if len(triangles) <= 4000 else 2 if len(triangles) <= 16000 else 1
    tiles = []
    for i in range(steps):
        for j in range(steps - i):
            tiles.append(((i, j), (i + 1, j), (i, j + 1)))
            if i + j + 1 < steps:
                tiles.append(((i + 1, j), (i + 1, j + 1), (i, j + 1)))
    uv = np.asarray(tiles, dtype=np.float32) / steps
    weights = np.concatenate((1 - uv.sum(axis=2, keepdims=True), uv), axis=2)
    centers = weights.mean(axis=1)
    points = (centers @ positions[triangles]).reshape(-1, 3)
    directions = (centers @ normals[triangles]).reshape(-1, 3)
    lengths = np.linalg.norm(directions, axis=1, keepdims=True)
    np.divide(directions, lengths, out=directions, where=lengths > 0)
    # Blender transforms the projection direction as a normal. The BVH is in
    # target-local space, so transform it back there after the normal transform.
    inverse = np.asarray(matrix.inverted_safe().to_3x3())
    local_rays = -(directions @ inverse @ inverse.T)
    return points, directions, local_rays, positions[triangles], weights


def projection_tree(sources):
    vertices, faces = [], []
    offset = 0
    for mesh, matrix in sources:
        triangles = mesh_triangles(mesh, "vertices")
        if not len(triangles):
            continue
        points = mesh_points(mesh, matrix)
        if matrix.is_negative:
            triangles = triangles[:, ::-1]
        faces.append(triangles + offset)
        vertices.append(points)
        offset += len(points)
    if faces:
        return BVHTree.FromPolygons(np.concatenate(vertices), np.concatenate(faces), all_triangles=True)
    return None


def projection_warnings(samples, tree, extrusion):
    points, directions, rays, triangles, weights = samples
    origins = points + directions * extrusion
    faces = np.zeros(len(points), dtype=np.uint8)
    if tree is None:
        faces.fill(1)
    else:
        cast = tree.ray_cast
        for index, (origin, ray) in enumerate(zip(origins, rays)):
            _, normal, hit, _ = cast(origin, ray)
            if hit is None:
                faces[index] = 1
            elif normal.dot(ray) > 0:
                faces[index] = 2
    warnings = []
    for kind in (1, 2):
        triangle_ids, tile_ids = np.divmod(np.flatnonzero(faces == kind), len(weights))
        warnings.append((weights[tile_ids] @ triangles[triangle_ids]).reshape(-1, 3))
    return warnings


def draw_projection(graph, target, sources, extrusion):
    inverse = target.matrix_world.inverted_safe()
    sources = [obj.evaluated_get(graph) for obj in sources]
    transforms = [inverse @ obj.matrix_world for obj in sources]
    key = (graph.as_pointer(), target.original.session_uid,
           tuple(tuple(row) for row in target.matrix_world),
           tuple((obj.original.session_uid, tuple(tuple(row) for row in matrix))
                 for obj, matrix in zip(sources, transforms)))
    if _projection_cache.get("key") != key:
        _projection_cache.clear()
        _projection_cache.update(key=key,
                                 samples=projection_samples(target.data, target.matrix_world),
                                 tree=projection_tree((obj.data, matrix) for obj, matrix in zip(sources, transforms)),
                                 shader=gpu.shader.from_builtin('UNIFORM_COLOR'))
    shader = _projection_cache["shader"]
    if _projection_cache.get("extrusion") != extrusion:
        warnings = projection_warnings(_projection_cache["samples"], _projection_cache["tree"], extrusion)
        colors = ((1, 0.01, 0.02, 0.9), (1, 0.33, 0.01, 0.9))
        _projection_cache["batches"] = [(color, batch_for_shader(shader, 'TRIS', {"pos": points}))
                                        for color, points in zip(colors, warnings) if len(points)]
        _projection_cache["extrusion"] = extrusion
    batches = _projection_cache["batches"]
    if not batches:
        return
    previous_depth = gpu.state.depth_test_get()
    previous_mask = gpu.state.depth_mask_get()
    previous_blend = gpu.state.blend_get()
    try:
        gpu.state.depth_test_set('LESS_EQUAL')
        gpu.state.depth_mask_set(False)
        gpu.state.blend_set('ALPHA')
        with gpu.matrix.push_pop(), gpu.matrix.push_pop_projection():
            # Bias only the overlay depth so the tiles sit over the mesh without z-fighting.
            projection = gpu.matrix.get_projection_matrix()
            projection[2] -= 0.00002 * projection[3]
            gpu.matrix.load_projection_matrix(projection)
            gpu.matrix.multiply_matrix(target.matrix_world)
            shader.bind()
            for color, batch in batches:
                shader.uniform_float("color", color)
                batch.draw(shader)
    finally:
        gpu.state.blend_set(previous_blend)
        gpu.state.depth_mask_set(previous_mask)
        gpu.state.depth_test_set(previous_depth)


def draw_overlays():
    context = bpy.context
    settings = context.scene.blendbake
    if not (settings.preview_cage or settings.preview_bake_errors):
        return
    if context.mode != 'OBJECT' or not context.space_data.overlay.show_overlays:
        return
    low, sources = targets(context)
    if low is None:
        low = context.view_layer.objects.active
        if not settings.preview_cage or settings.low_target or not low or low.type != 'MESH' or not low.select_get():
            return
    graph = context.evaluated_depsgraph_get()
    evaluated = low.evaluated_get(graph)
    mesh = evaluated.data
    if not mesh.polygons:
        return
    if settings.preview_cage:
        draw_cage(context, settings, low, sources, graph, evaluated)
    if settings.preview_bake_errors and sources and low.visible_get(view_layer=context.view_layer,
                                                                   viewport=context.space_data):
        draw_projection(graph, evaluated, sources, settings.extrusion)


def draw_cage(context, settings, low, sources, graph, evaluated):
    mesh = evaluated.data
    surface = settings.cage_style == 'SURFACE'
    visible = [obj.evaluated_get(graph) for obj in sources if settings.highlight_outside
               and obj.visible_get(view_layer=context.view_layer, viewport=context.space_data)]
    inverse = evaluated.matrix_world.inverted_safe()
    transforms = [inverse @ obj.matrix_world for obj in visible]
    source_key = tuple((obj.original.session_uid, tuple(value for row in matrix for value in row))
                       for obj, matrix in zip(visible, transforms))
    key = (graph.as_pointer(), low.session_uid, settings.extrusion, surface, source_key)
    if key not in _cage_cache:
        positions, edges = cage_lines(mesh, settings.extrusion)
        shader = gpu.shader.from_builtin('UNIFORM_COLOR')
        if surface or visible:
            triangles = mesh_triangles(mesh, "loops")
        if surface:
            batch = batch_for_shader(shader, 'TRIS', {"pos": positions}, indices=triangles)
        else:
            batch = batch_for_shader(shader, 'LINES', {"pos": positions}, indices=edges)
        red_batches = []
        if visible:
            cage, tolerance = cage_tree(positions, triangles)
            for obj, matrix in zip(visible, transforms):
                outside = outside_geometry(obj.data, matrix, cage, tolerance)
                if len(outside):
                    red_batches.append(batch_for_shader(shader, 'TRIS', {"pos": outside}))
        _cage_cache.clear()
        _cage_cache[key] = shader, batch, red_batches
    shader, batch, red_batches = _cage_cache[key]
    previous_depth = gpu.state.depth_test_get()
    previous_mask = gpu.state.depth_mask_get()
    previous_blend = gpu.state.blend_get()
    try:
        gpu.state.depth_test_set('LESS_EQUAL' if surface else 'NONE')
        gpu.state.depth_mask_set(False)
        gpu.state.blend_set('ALPHA' if surface else 'NONE')
        with gpu.matrix.push_pop():
            gpu.matrix.multiply_matrix(evaluated.matrix_world)
            shader.bind()
            alpha = 1 - settings.transparency / 100 if surface else 1
            shader.uniform_float("color", (0.04, 0.95, 0.85, alpha))
            batch.draw(shader)
            gpu.state.depth_test_set('LESS_EQUAL')
            shader.uniform_float("color", (1.0, 0.005, 0.005, 1.0))
            for red_batch in red_batches:
                red_batch.draw(shader)
    finally:
        gpu.state.blend_set(previous_blend)
        gpu.state.depth_mask_set(previous_mask)
        gpu.state.depth_test_set(previous_depth)


def managed_node(tree, role, kind):
    for node in tree.nodes:
        if node.get(TAG) == role and node.bl_idname == kind:
            return node
    node = tree.nodes.new(kind)
    node[TAG] = role
    return node


def attach_normal(mat, image, uv, flips):
    tree = mat.node_tree
    shaders = [n for n in tree.nodes if n.type.startswith("BSDF_") and n.inputs.get("Normal")]
    if not shaders:
        raise ValueError(f"{mat.name}: a top-level BSDF with a Normal input is required")
    anchor = shaders[0].location
    normal = managed_node(tree, "normal", "ShaderNodeNormalMap")
    normal.location = (anchor.x - 210, anchor.y - 150)
    normal.uv_map = uv
    texture = managed_node(tree, "image", "ShaderNodeTexImage")
    texture.location = (anchor.x - 710, normal.location.y)
    coords = managed_node(tree, "uv", "ShaderNodeUVMap")
    coords.uv_map = uv
    coords.location = (texture.location.x - 200, texture.location.y)
    tree.links.new(coords.outputs["UV"], texture.inputs["Vector"])
    source = texture.outputs["Color"]
    # Blender previews tangent normals in +X, +Y, +Z convention.
    correction = next((n for n in tree.nodes if n.get(TAG) == "decode"), None)
    if any(flips):
        correction = managed_node(tree, "decode", "ShaderNodeVectorMath")
        correction.operation = "MULTIPLY_ADD"
        correction.label = "Decode flipped channels"
        correction.location = (anchor.x - 435, normal.location.y)
        correction.inputs[1].default_value = tuple(-1 if v else 1 for v in flips)
        correction.inputs[2].default_value = tuple(int(v) for v in flips)
        tree.links.new(source, correction.inputs[0])
        source = correction.outputs[0]
    elif correction:
        tree.nodes.remove(correction)
    tree.links.new(source, normal.inputs["Color"])
    for shader in shaders:
        tree.links.new(normal.outputs["Normal"], shader.inputs["Normal"])
    tree.nodes.active = texture
    texture.image = image


def baked_texture(obj):
    for slot in obj.material_slots:
        tree = slot.material.node_tree if slot.material else None
        if tree:
            texture = next((node for node in tree.nodes if node.get(TAG) == "image"
                            and node.type == 'TEX_IMAGE' and node.image), None)
            if texture:
                uv = next((node.uv_map for node in tree.nodes if node.get(TAG) == "uv"
                           and node.type == 'UVMAP'), "")
                return texture.image, uv
    return None, ""


def normal_preview(obj):
    return next((modifier for modifier in obj.modifiers if modifier.type == 'NODES'
                 and modifier.node_group and modifier.node_group.get(TAG) == "normal_preview"), None)


def preview_shader(modifier):
    return modifier.node_group.nodes["Set Material"].inputs["Material"].default_value


def update_normal_preview(modifier, image, uv):
    nodes = preview_shader(modifier).node_tree.nodes
    nodes["Image Texture"].image = image
    nodes["UV Map"].uv_map = uv


def add_normal_preview(obj, image, uv):
    name = "BlendBake Normal Preview"
    material = bpy.data.materials.new(name)
    group = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    group[TAG] = "normal_preview"
    modifier = None
    try:
        material.use_nodes = True
        tree = material.node_tree
        tree.nodes.clear()
        coords = tree.nodes.new('ShaderNodeUVMap')
        texture = tree.nodes.new('ShaderNodeTexImage')
        emission = tree.nodes.new('ShaderNodeEmission')
        output = tree.nodes.new('ShaderNodeOutputMaterial')
        coords.location = (-600, 0)
        texture.location = (-400, 0)
        emission.location = (-80, 0)
        output.location = (140, 0)
        tree.links.new(coords.outputs["UV"], texture.inputs["Vector"])
        tree.links.new(texture.outputs["Color"], emission.inputs["Color"])
        tree.links.new(emission.outputs[0], output.inputs["Surface"])

        group.interface.new_socket(name="Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
        group.interface.new_socket(name="Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
        incoming = group.nodes.new('NodeGroupInput')
        outgoing = group.nodes.new('NodeGroupOutput')
        assign = group.nodes.new('GeometryNodeSetMaterial')
        incoming.location = (-220, 0)
        outgoing.location = (220, 0)
        assign.inputs["Material"].default_value = material
        group.links.new(incoming.outputs["Geometry"], assign.inputs["Geometry"])
        group.links.new(assign.outputs["Geometry"], outgoing.inputs["Geometry"])

        modifier = obj.modifiers.new(name, 'NODES')
        modifier.show_render = False
        modifier.show_in_editmode = False
        modifier.node_group = group
        update_normal_preview(modifier, image, uv)
    except Exception:
        if modifier:
            obj.modifiers.remove(modifier)
        bpy.data.node_groups.remove(group)
        bpy.data.materials.remove(material)
        raise


def remove_normal_preview(obj, modifier):
    group = modifier.node_group
    material = preview_shader(modifier)
    obj.modifiers.remove(modifier)
    if not group.users:
        bpy.data.node_groups.remove(group)
    if material and not material.users:
        bpy.data.materials.remove(material)


def export_png(image, folder, object_name):
    if folder.startswith("//") and not bpy.data.filepath:
        raise ValueError("Save the blend file or select an absolute PNG folder")
    directory = Path(bpy.path.abspath(folder)).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / (bpy.path.clean_name(object_name) + "_Normal.png")
    with tempfile.NamedTemporaryFile(dir=directory, prefix=".blendbake-", suffix=".png", delete=False) as temp:
        pending = Path(temp.name)
    try:
        image.file_format = "PNG"
        image.filepath_raw = str(pending)
        image.save()
        image.pack()
        os.replace(pending, destination)
        image.filepath_raw = str(destination)
        for packed in image.packed_files:
            packed.filepath = str(destination)
    finally:
        pending.unlink(missing_ok=True)
    return destination


@contextmanager
def bake_device(context, mode):
    cycles = context.scene.cycles
    previous = cycles.device
    preferences = context.preferences.addons["cycles"].preferences
    backend = preferences.compute_device_type
    changed = []
    try:
        if mode == "GPU":
            for kind in dict.fromkeys((backend, "OPTIX", "CUDA", "HIP", "METAL", "ONEAPI")):
                if kind == "NONE":
                    continue
                try:
                    preferences.compute_device_type = kind
                except TypeError:
                    continue
                devices = preferences.get_devices_for_type(kind)
                available = [d for d in devices if d.type == kind]
                if available:
                    enabled = [d for d in available if d.use] or available[:1]
                    for device in devices:
                        use = device in enabled
                        if device.use != use:
                            changed.append((device, device.use))
                            device.use = use
                    break
            else:
                raise ValueError("No compatible Cycles GPU found. Select CPU or Scene.")
        if mode != "SCENE":
            cycles.device = mode
        yield
    finally:
        cycles.device = previous
        for device, use in changed:
            device.use = use
        if preferences.compute_device_type != backend:
            preferences.compute_device_type = backend


def bake(context, low, sources, settings):
    previous_active = context.view_layer.objects.active
    uv = low.data.uv_layers.active
    if not uv:
        raise ValueError("Unwrap the low-poly mesh and select its UV map first")
    if not low.is_editable or not low.data.is_editable:
        raise ValueError("The low-poly object and mesh must be editable")
    for obj in (low, *sources):
        if not obj.data.polygons:
            raise ValueError(f"{obj.name} has no faces")
        if obj.hide_render:
            raise ValueError(f"Enable render visibility on {obj.name}")
    scene = context.scene
    old_engine = scene.render.engine
    saved_bake = {}
    size = int(settings.size)
    flips = (settings.flip_x, settings.flip_y, settings.flip_z)
    image = bpy.data.images.new(low.name + "_Normal", width=size, height=size, alpha=False, is_data=True)
    originals = [slot.material for slot in low.material_slots]
    prepared = {}
    created = []
    target_mat = bpy.data.materials.new('BlendBake Temporary Target')
    old_images = {n.image for m in originals if m and m.node_tree for n in m.node_tree.nodes if n.get(TAG) == "image" and n.type == "TEX_IMAGE" and n.image}
    old_mesh = low.data
    copied_mesh = None
    committed = False
    slots_touched = False
    preview = normal_preview(low)
    preview_visible = preview.show_viewport if preview else False
    try:
        if preview_visible:
            preview.show_viewport = False
        shared = {slot.material for obj in bpy.data.objects if obj != low
                  for slot in obj.material_slots if slot.material in originals}
        for original in dict.fromkeys(originals or [None]):
            mat = original
            if original is None:
                mat = bpy.data.materials.new(low.name + " Material")
                created.append(mat)
            elif original in shared or not original.is_editable:
                mat = original.copy()
                created.append(mat)
            mat.use_nodes = True
            if not any(n.type.startswith("BSDF_") and n.inputs.get("Normal") for n in mat.node_tree.nodes):
                raise ValueError(f"{mat.name}: a top-level BSDF with a Normal input is required")
            prepared[original] = mat
        target_mat.use_nodes = True
        nodes = target_mat.node_tree.nodes
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = image
        nodes.active = tex
        if old_mesh.users > 1:
            copied_mesh = old_mesh.copy()
            low.data = copied_mesh
        slots_touched = True
        if originals:
            for slot, original in zip(low.material_slots, originals):
                slot.material = target_mat
        else:
            low.data.materials.append(target_mat)
        context.view_layer.objects.active = low
        scene.render.engine = "CYCLES"
        props = scene.render.bake
        overrides = dict(use_selected_to_active=True, use_cage=False, cage_extrusion=settings.extrusion,
                         max_ray_distance=0.0, normal_space="TANGENT", target="IMAGE_TEXTURES",
                         use_clear=True, margin=16 if size == 2048 else 32)
        for channel, axis, flip in zip("rgb", "XYZ", flips):
            overrides["normal_" + channel] = ("NEG_" if flip else "POS_") + axis
        for key, value in overrides.items():
            saved_bake[key] = getattr(props, key)
            setattr(props, key, value)
        meshes = [low, *sources]
        with context.temp_override(object=low, active_object=low, selected_objects=meshes,
                                   selected_editable_objects=meshes):
            with bake_device(context, settings.bake_device):
                result = bpy.ops.object.bake(type="NORMAL", uv_layer=uv.name, save_mode="INTERNAL")
        if "FINISHED" not in result:
            raise RuntimeError("Cycles did not finish the bake")
        destination = None
        if settings.output_dir:
            destination = export_png(image, settings.output_dir, low.name)
        else:
            image.pack()
        for mat in prepared.values():
            attach_normal(mat, image, uv.name, flips)
        for slot, original in zip(low.material_slots, originals or [None]):
            slot.material = prepared[original]
        committed = True
    finally:
        context.view_layer.objects.active = previous_active
        for key, value in saved_bake.items():
            setattr(scene.render.bake, key, value)
        scene.render.engine = old_engine
        if not committed:
            if slots_touched:
                if originals:
                    for slot, original in zip(low.material_slots, originals):
                        slot.material = original
                else:
                    low.data.materials.clear()
            if copied_mesh:
                low.data = old_mesh
                bpy.data.meshes.remove(copied_mesh)
            for mat in created:
                bpy.data.materials.remove(mat)
            bpy.data.images.remove(image)
        bpy.data.materials.remove(target_mat)
        if preview_visible:
            preview.show_viewport = True
    if preview:
        update_normal_preview(preview, image, uv.name)
    for previous in old_images:
        if not previous.users:
            bpy.data.images.remove(previous)
    return image, destination


class BB_OT_source_slot(bpy.types.Operator):
    bl_idname = "blendbake.source_slot"
    bl_label = "Edit High-poly Sources"
    bl_options = {'UNDO', 'INTERNAL'}
    index: IntProperty(default=-1)

    def execute(self, context):
        settings = context.scene.blendbake
        if self.index == -1:
            low, sources = targets(context)
            if low and not settings.low_target:
                settings.low_target = low
            if sources and not settings.high_sources:
                for obj in sources:
                    settings.high_sources.add().mesh = obj
            else:
                settings.high_sources.add()
        elif 0 <= self.index < len(settings.high_sources):
            settings.high_sources.remove(self.index)
        return {'FINISHED'}


class BB_OT_visibility(bpy.types.Operator):
    bl_idname = "blendbake.visibility"
    bl_label = "Toggle Viewport Visibility"
    bl_options = {'UNDO', 'INTERNAL'}
    role: EnumProperty(items=[('LOW', "Low", ""), ('HIGH', "High", "")])

    def execute(self, context):
        low, sources = targets(context)
        objects = ([low] if low else []) if self.role == 'LOW' else sources
        if not objects:
            return {'CANCELLED'}
        settings = context.scene.blendbake
        # Hiding can clear selection. Keep the bake pair addressable for Show and Bake.
        if not settings.low_target:
            settings.low_target = low
        if not settings.high_sources:
            for obj in sources:
                settings.high_sources.add().mesh = obj
        hide = not all(obj.hide_get() for obj in objects)
        for obj in objects:
            obj.hide_set(hide)
        return {'FINISHED'}


class BB_OT_auto_fit_cage(bpy.types.Operator):
    bl_idname = "blendbake.auto_fit_cage"
    bl_label = "Auto Fit Cage"
    bl_description = "Find the smallest tested extrusion that covers the high-poly samples or reduce the amount outside"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        low, sources = targets(context)
        if not low or not sources:
            self.report({'ERROR'}, "Set a low-poly target and at least one high-poly source")
            return {'CANCELLED'}

        layer = context.view_layer
        settings = context.scene.blendbake
        # The bake and fit both use evaluated meshes, including hidden sources.
        hidden = [obj for obj in (low, *sources) if obj.hide_get(view_layer=layer)]
        try:
            for obj in hidden:
                obj.hide_set(False, view_layer=layer)
            graph = context.evaluated_depsgraph_get()
            target = low.evaluated_get(graph)
            inverse = target.matrix_world.inverted_safe()
            geometry = []
            for source in sources:
                evaluated = source.evaluated_get(graph)
                geometry.append((mesh_points(evaluated.data, inverse @ evaluated.matrix_world),
                                 mesh_triangles(evaluated.data, "vertices")))
            result = fit_cage(target.data, geometry, settings.extrusion, settings.fit_minimum)
        finally:
            for obj in hidden:
                obj.hide_set(True, view_layer=layer)

        if result is None:
            self.report({'WARNING'}, "Auto Fit requires faces on the low-poly target and high-poly sources")
            return {'CANCELLED'}

        distance, outside, total = result
        settings.extrusion = distance
        settings.preview_cage = True
        settings.highlight_outside = True
        if outside:
            self.report({'WARNING'}, f"Cage Extrusion {distance:.6g}: {outside:,} of {total:,} samples still outside")
        else:
            self.report({'INFO'}, f"Cage Extrusion fitted to {distance:.6g}")
        return {'FINISHED'}


class BB_OT_normal_preview(bpy.types.Operator):
    bl_idname = "blendbake.normal_preview"
    bl_label = "Preview Normal Texture"
    bl_description = "Toggle a viewport shader that displays the baked tangent normal map as RGB on the low-poly mesh"
    bl_options = {"UNDO"}

    def execute(self, context):
        low, _ = targets(context)
        if not low or not low.is_editable:
            self.report({'WARNING'}, "Select an editable low-poly mesh")
            return {'CANCELLED'}
        modifier = normal_preview(low)
        if modifier:
            remove_normal_preview(low, modifier)
        else:
            image, uv = baked_texture(low)
            if not image:
                self.report({'WARNING'}, "Bake a normal map for this low-poly mesh first")
                return {'CANCELLED'}
            add_normal_preview(low, image, uv)
            if context.area and context.area.type == 'VIEW_3D':
                shading = context.space_data.shading
                if shading.type in {'SOLID', 'WIREFRAME'}:
                    shading.type = 'MATERIAL'
        redraw_views()
        return {'FINISHED'}


class BB_OT_bake(bpy.types.Operator):
    bl_idname = "blendbake.bake"
    bl_label = "Bake Normal Map"
    bl_options = {"UNDO"}

    def execute(self, context):
        low, sources = targets(context)
        if not low or not sources:
            self.report({"ERROR"}, "Set Low-poly and select at least one high-poly mesh in Object Mode")
            return {"CANCELLED"}
        hidden = [obj for obj in (low, *sources) if obj.hide_get()]
        try:
            for obj in hidden:
                obj.hide_set(False)
            image, destination = bake(context, low, sources, context.scene.blendbake)
        except Exception as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        finally:
            for obj in hidden:
                obj.hide_set(True)
        self.report({"INFO"}, f"Saved {destination}" if destination else f"Baked {image.name} onto {low.name}")
        return {"FINISHED"}


class BB_PT_panel(bpy.types.Panel):
    bl_label = NAME
    bl_idname = "BB_PT_blendbake"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = NAME

    def draw(self, context):
        layout = self.layout
        settings = context.scene.blendbake
        layout.prop(settings, "low_target")
        low, sources = targets(context)
        for index, item in enumerate(settings.high_sources):
            row = layout.row(align=True)
            row.prop(item, "mesh")
            row.operator("blendbake.source_slot", text="", icon='X').index = index
        layout.operator("blendbake.source_slot", text="Add High-poly", icon='ADD')
        row = layout.row(align=True)
        for role, objects in (('LOW', [low] if low else []), ('HIGH', sources)):
            cell = row.row(align=True)
            cell.enabled = bool(objects)
            hidden = bool(objects) and all(obj.hide_get() for obj in objects)
            label = ("Show " if hidden else "Hide ") + role.title()
            cell.operator("blendbake.visibility", text=label, icon='HIDE_ON' if hidden else 'HIDE_OFF').role = role
        if low and sources:
            layout.label(text=f"Low: {low.name}")
            layout.label(text=f"High: {sources[0].name}" if len(sources) == 1 else f"High: {len(sources)} meshes")
        else:
            if context.mode != "OBJECT":
                layout.label(text="Switch to Object Mode")
            elif settings.high_sources:
                layout.label(text="Set Low-poly and High-poly meshes")
            elif settings.low_target:
                layout.label(text="Select a high-poly mesh")
            else:
                layout.label(text="Select low, then Shift-select high")
                layout.label(text="Or set Low-poly above")
        settings = context.scene.blendbake
        layout.prop(settings, "size", expand=True)
        layout.prop(settings, "bake_device")
        row = layout.row(align=True)
        row.label(text="Flip")
        for key in ("flip_x", "flip_y", "flip_z"):
            row.prop(settings, key, toggle=True)
        layout.prop(settings, "extrusion")
        layout.prop(settings, "fit_minimum")
        fit_row = layout.row()
        fit_row.enabled = bool(low and sources)
        fit_row.operator("blendbake.auto_fit_cage")
        layout.prop(settings, "preview_bake_errors", toggle=True, icon="ERROR")
        if settings.preview_bake_errors and low and sources:
            layout.label(text="Red: No high-poly hit")
            layout.label(text="Orange: Back-face hit")
        layout.prop(settings, "preview_cage", toggle=True, icon="MOD_WIREFRAME")
        if settings.preview_cage:
            layout.prop(settings, "highlight_outside")
            layout.prop(settings, "cage_style", expand=True)
            if settings.cage_style == 'SURFACE':
                layout.prop(settings, "transparency", slider=True)
        layout.prop(settings, "output_dir")
        row = layout.row()
        row.enabled = bool(low and sources)
        row.operator("blendbake.bake")
        preview_row = layout.row()
        preview_row.enabled = bool(low and low.is_editable)
        preview_row.operator("blendbake.normal_preview", icon='TEXTURE',
                             depress=bool(low and normal_preview(low)))


def refresh(prefs, context):
    if BB_PT_panel.is_registered:
        bpy.utils.unregister_class(BB_PT_panel)
    if prefs is None or prefs.show_panel:
        BB_PT_panel.bl_category = (prefs.category.strip() if prefs else "") or NAME
        bpy.utils.register_class(BB_PT_panel)


class BB_OT_uninstall(bpy.types.Operator):
    bl_idname = "preferences.blendbake_uninstall"
    bl_label = "Uninstall BlendBake"

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        _, repo_name, package = __package__.split(".", 2)
        repo = next(r for r in context.preferences.extensions.repos if r.module == repo_name)
        return bpy.ops.extensions.package_uninstall(repo_directory=repo.directory, pkg_id=package)


class BB_Preferences(bpy.types.AddonPreferences):
    bl_idname = __package__
    show_panel: BoolProperty(name="Show sidebar Panel", default=True, update=refresh)
    category: StringProperty(name="Category", default=NAME, update=refresh)

    def draw(self, context):
        self.layout.prop(self, "show_panel")
        self.layout.prop(self, "category")
        self.layout.operator("preferences.blendbake_uninstall", text="Uninstall")


classes = (BB_HighSource, BB_Settings, BB_OT_source_slot, BB_OT_visibility,
           BB_OT_auto_fit_cage, BB_OT_normal_preview, BB_OT_bake, BB_OT_uninstall, BB_Preferences)


def register():
    global _draw_handle
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.blendbake = PointerProperty(type=BB_Settings)
    addon = bpy.context.preferences.addons.get(__package__)
    refresh(addon.preferences if addon else None, bpy.context)
    subscribe_selection()
    bpy.app.handlers.load_post.append(reset_selection)
    observe_selection()
    bpy.app.handlers.depsgraph_update_post.append(invalidate_cage)
    if not bpy.app.background:
        _draw_handle = bpy.types.SpaceView3D.draw_handler_add(draw_overlays, (), 'WINDOW', 'POST_VIEW')


def unregister():
    global _draw_handle
    if _draw_handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_draw_handle, 'WINDOW')
        _draw_handle = None
    bpy.app.handlers.depsgraph_update_post.remove(invalidate_cage)
    _cage_cache.clear()
    _projection_cache.clear()
    for obj in bpy.data.objects:
        if obj.type == 'MESH' and obj.is_editable:
            for modifier in list(obj.modifiers):
                if modifier.type == 'NODES' and modifier.node_group and modifier.node_group.get(TAG) == "normal_preview":
                    remove_normal_preview(obj, modifier)
    redraw_views()
    bpy.msgbus.clear_by_owner(_selection_owner)
    bpy.app.handlers.load_post.remove(reset_selection)
    _first_mesh.clear()
    if BB_PT_panel.is_registered:
        bpy.utils.unregister_class(BB_PT_panel)
    del bpy.types.Scene.blendbake
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


