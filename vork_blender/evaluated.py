# SPDX-License-Identifier: GPL-3.0-or-later
"""Translate the render dependency graph without invoking Blender operators."""
import json
from pathlib import Path

import bpy
import numpy as np
from .material_export import MaterialWriter, store_asset
from .geometry import uv_attribute, color_attribute, numeric_attribute
from .source_coordinates import GENERATED, generated_values, needs_generated, evaluated_space
from .fields import density, strands, particle_paths
from .materials import UnsupportedMaterial
from .world import UnsupportedWorld
from .pose import affine_factors, basis_matrix
from .shot import camera, light
from .visibility import flags
from .world import translate, preprocess_image
from .world_hdr import write_image


def array(collection, name, width=1, dtype=np.float32):
    data = np.empty(len(collection)*width, dtype)
    collection.foreach_get(name, data)
    return data.reshape(-1, width) if width > 1 else data


def shader_fields(ob, mesh, fields, vertices):
    original = ob.original
    if needs_generated(ob):
        space = evaluated_space(original, True)
        if space:
            center, size = (np.asarray(v, np.float32) for v in space)
            fields[GENERATED] = (fields['POSITION'] - center) / (2 * size) + .5
        else:
            values = generated_values(original)
            if values is not None and len(values) == len(mesh.vertices)*3:
                fields[GENERATED] = np.asarray(values).reshape(-1, 3)[vertices]
    names, seen, tangent_maps, uv_maps = set(), set(), set(), set()
    def visit(tree):
        if not tree or tree in seen:
            return
        seen.add(tree)
        for node in tree.nodes:
            if node.type == 'GROUP':
                visit(node.node_tree)
            elif node.type == 'ATTRIBUTE' and node.attribute_type == 'GEOMETRY':
                names.add(node.attribute_name)
            elif node.type == 'UVMAP':
                uv_maps.add(node.uv_map)
            elif ((node.type == 'TEX_COORD' and node.outputs['UV'].is_linked)
                  or node.type in {'TEX_IMAGE', 'TANGENT'}):
                uv_maps.add('')
            elif node.type == 'NORMAL_MAP' and node.space == 'TANGENT':
                tangent_maps.add(node.uv_map)
                uv_maps.add(node.uv_map)
            elif node.type == 'VERTEX_COLOR':
                names.add(node.layer_name)
    for slot in ob.material_slots:
        if slot.material:
            visit(slot.material.node_tree)
    for layer in mesh.uv_layers:
        if layer.active_render and ('' in tangent_maps or layer.name in tangent_maps):
            try:
                mesh.calc_tangents(uvmap=layer.name)
            except RuntimeError:
                # Without TANGENT the shader compiler reports the affected socket.
                break
            fields['TANGENT'] = np.column_stack((array(mesh.loops, 'tangent', 3),
                                                 array(mesh.loops, 'bitangent_sign')))
            break
    for layer in mesh.uv_layers:
        if layer.name not in uv_maps and not (layer.active_render and '' in uv_maps):
            continue
        uv = array(layer.data, 'uv', 2)
        uv[:, 1] = 1 - uv[:, 1]
        fields[uv_attribute(layer.name)] = uv
        if layer.active_render:
            fields['TEXCOORD_0'] = fields[uv_attribute()] = uv
    colors = mesh.color_attributes
    active = colors[colors.render_color_index].name if 0 <= colors.render_color_index < len(colors) else None
    if '' in names and active:
        names.add(active)
    for name in sorted(names):
        attr = mesh.attributes.get(name)
        if not attr or attr.domain not in ('POINT', 'CORNER', 'FACE'):
            continue
        spec = {'FLOAT': ('value', 1), 'FLOAT2': ('vector', 2), 'FLOAT_VECTOR': ('vector', 3),
                'BYTE_COLOR': ('color', 4), 'FLOAT_COLOR': ('color', 4)}.get(attr.data_type)
        if not spec:
            continue
        values = array(attr.data, *spec)
        if attr.domain == 'POINT':
            values = values[vertices]
        elif attr.domain == 'FACE':
            values = np.repeat(values, array(mesh.polygons, 'loop_total', dtype=np.int32), axis=0)
        if spec[0] == 'color':
            fields[color_attribute(name)] = values
            if active == name:
                fields[color_attribute()] = values
        else:
            fields[numeric_attribute(name)] = values


def triangles(mesh, ob, checkpoint=lambda: None):
    mesh.calc_loop_triangles()
    if not mesh.loop_triangles:
        return
    loops = array(mesh.loop_triangles, 'loops', 3, np.int32)
    checkpoint()
    slots = array(mesh.loop_triangles, 'material_index', dtype=np.int32)
    vertices = array(mesh.loops, 'vertex_index', dtype=np.int32)
    fields = {'POSITION': array(mesh.vertices, 'co', 3)[vertices],
              'NORMAL': array(mesh.corner_normals, 'vector', 3)}
    checkpoint()
    shader_fields(ob, mesh, fields, vertices)
    checkpoint()
    # Loop indices already address the corner attributes. When the whole
    # mesh shares a material, no per-material compaction is needed.
    if slots.min() == slots.max():
        yield int(slots[0]), fields, loops.ravel().view('<u4')
        return
    for slot in np.unique(slots):
        checkpoint()
        used, indices = np.unique(loops[slots == slot].ravel(), return_inverse=True)
        selected = {id(v): v[used] for v in fields.values()}
        yield int(slot), {k: selected[id(v)] for k, v in fields.items()}, indices.astype('<u4')


class Refusal(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def snapshot(graph, root, *, track_motion=False, cancelled=lambda: False):
    def checkpoint():
        if cancelled():
            from .bridge import Cancelled
            raise Cancelled()

    checkpoint()
    sc = graph.scene_eval
    r = sc.render
    size = [max(1, n*r.resolution_percentage//100) for n in (r.resolution_x, r.resolution_y)]
    writer = MaterialWriter(root, best_effort=True, native_axes=True)
    issues, nodes, geometry, buffers, bindings, meshes = [], [], {}, {}, {}, {}
    def warn(reason, detail, obj='', material='', node='', fix=''):
        issues.append(dict(object=obj, material=material, node=node,
                           reason=reason, effect=detail, alternative=fix))
    if r.use_border:
        warn('Render region', 'Renders the full camera and crops to the region',
             fix='Reduce resolution for faster previews')
    if r.use_motion_blur and any(layer.use_pass_z or layer.use_pass_normal or layer.use_pass_diffuse_color
                                 for layer in sc.view_layers if layer.use):
        warn('Motion blur passes', 'Depth, Normal and Diffuse Color use the last shutter sample',
             fix='Disable motion blur to export these passes at frame time')
    if r.use_multiview:
        raise Refusal('multiview', 'Stereo and multiview are unavailable. Disable Stereoscopy and render one camera at a time.')
    for layer in sc.view_layers:
        if not layer.use:
            continue
        if layer.material_override:
            warn('Layer material override', f'{layer.name} uses the original object materials',
                 fix='Assign the override material to the objects before rendering')
        for prop, label in [('cryptomatte_object', 'Cryptomatte Object'), ('cryptomatte_material', 'Cryptomatte Material'),
                            ('cryptomatte_asset', 'Cryptomatte Asset')]:
            if getattr(layer, 'use_pass_'+prop, False):
                warn('Cryptomatte IDs', f'{label} uses exported node and material addresses, not Blender names',
                     fix='Use full-float multilayer EXR and check IDs after topology changes')
    comp = getattr(sc, 'compositing_node_group', None)
    if comp and r.use_compositing:
        for node in comp.nodes:
            if node.type == 'R_LAYERS':
                for socket in node.outputs:
                    if socket.is_linked and not socket.name.startswith('Crypto') and socket.name not in {'Image', 'Alpha', 'Depth', 'Normal', 'DiffCol', 'Diffuse Color'}:
                        warn('Unsupported compositor pass', f'{socket.name} unavailable',
                             node=node.name, fix='Use the Combined image or render the pass separately')
    for font in bpy.data.fonts:
        if font.users and font.filepath != '<builtin>' and not font.packed_file:
            if not Path(bpy.path.abspath(font.filepath, library=font.library)).is_file():
                warn('Missing font', 'Text can be absent or use a fallback', font.name,
                     fix='Relink the font and pack it in the blend file')
    for image in bpy.data.images:
        if image.users and image.source in {'FILE', 'MOVIE'} and not image.packed_file:
            if not Path(bpy.path.abspath(image.filepath, library=image.library)).is_file():
                warn('Missing image', 'Source texture unavailable', image.name,
                     fix='Relink the image or pack it in the blend file')
    if not sc.camera:
        raise Refusal('missing_camera', 'No active camera. Assign a scene camera before rendering.')
    try:
        try:
            world = translate(sc.world)
        except UnsupportedWorld:
            from .world_bake import isolated
            if not sc.world or not sc.world.node_tree or not sc.world.node_tree.get_output_node('CYCLES'):
                raise
            world = isolated(sc.world, root, sc.frame_current, cancelled)
            warn('Directional World', 'Cycles resampled the World at 2048 by 1024', 'World',
                 fix='Use a single environment image for direct export')
    except UnsupportedWorld as exc:
        warn(str(exc), 'Black world, no atmosphere', 'World', fix='Use a constant Background or environment image')
        world = translate(None)
    materials = dict(world.materials)
    if world.image is not None:
        write_image(root/'world.hdr', world.image, warn=warn)
        writer.images['world'] = dict(file='world.hdr', color_space='Linear Rec.709')
        preprocess_image(world.environment, root, sc.world.sun_threshold, sc.world.sun_angle)
    if world.environment is not None:
        nodes.append(world.environment)
    nodes.append(camera(sc, graph, size, materials, writer, root, True, warn))
    if r.use_motion_blur:
        warn('Motion blur', 'Four equally weighted shutter samples, custom curves ignored', fix='Use a flat shutter curve')
    def bind(ob, slot, attrs):
        mat = ob.material_slots[slot].material if 0 <= slot < len(ob.material_slots) else None
        if mat is None:
            materials['default'] = dict(inputs=dict(base_color=[.8]*3))
            return 'default'
        available = set(attrs)
        for name, buf in attrs.items():
            if name.startswith('_VORK_NUM_'):
                kind = buffers[buf]['type']
                available.add(name+'_'+('SCALAR' if kind == 'f32' else kind.upper()))
        uv0 = {name for name, buf in attrs.items() if buf == attrs.get('TEXCOORD_0')}
        variant = mat, frozenset(available), frozenset(uv0)
        if variant not in bindings:
            try:
                bindings[variant] = writer.write(mat, available_attributes=available, uv0_attributes=uv0)
            except UnsupportedMaterial as exc:
                warn(str(exc), 'Diffuse fallback', ob.name, mat.name,
                     fix='Use a Principled BSDF or bake the unsupported input')
                materials['default'] = dict(inputs=dict(base_color=[.8]*3))
                bindings[variant] = 'default'
        binding = bindings[variant]
        for row in writer.reports.get(binding, {}).get('substitutions', []):
            warn(row['reason'], row['replacement'], ob.name, mat.name, row['node']+'.'+row['socket'],
                 'Bake the input to an image texture')
        return binding

    # An emitter can hide its own mesh. Inspect its collection before
    # filtering hidden geometry because disabled collections produce no children.
    def check_collections(source):
        collections = []
        if source.instance_type == 'COLLECTION':
            collections.append(source.instance_collection)
        for system in source.particle_systems:
            if system.settings.render_type == 'COLLECTION':
                collections.append(system.settings.instance_collection)
        for collection in collections:
            if collection and collection.hide_render:
                warn('Hidden instance collection', f'{collection.name} can be absent from the render graph',
                     source.name, fix='Enable rendering on the collection and exclude the source from the view layer')
    def emit(parts, matrix, ob):
        if not parts:
            return
        child_rotation = None
        if matrix.to_3x3().is_orthogonal_axis_vectors:
            t, q, scale = matrix.decompose()
        else:
            from mathutils import Matrix
            left, scale, right = affine_factors(matrix.to_3x3())
            t = matrix.translation
            q = Matrix(left.tolist()).to_quaternion()
            inner = Matrix(right.tolist()).to_quaternion()
            child_rotation = [inner.x, inner.y, inner.z, inner.w]
        transform = dict(translation=list(t), scale=list(scale), rotation=[q.x,q.y,q.z,q.w])
        for key, binding in parts:
            name = 'object_'+str(len(nodes))
            mesh = dict(type='mesh', name=name, geometry=key, materials=[binding], **flags(ob))
            if child_rotation is None:
                nodes.append(dict(mesh, **transform))
            else:
                mesh['rotation'] = child_rotation
                nodes.append(dict(type='node', name=name+'_parent', children=[mesh], **transform))

    for inst in graph.object_instances:
        checkpoint()
        ob = inst.object
        if not inst.is_instance and not ob.hide_render:
            check_collections(ob)
        if not inst.show_self or ob.hide_render:
            continue
        if ob.type == 'LIGHT':
            node = light(inst, len(nodes), True, warn)
            if node:
                nodes.append(node)
            continue
        if ob.type in {'CAMERA', 'EMPTY', 'ARMATURE', 'LATTICE', 'SPEAKER', 'LIGHT_PROBE'}:
            continue
        gas = next((m.domain_settings for m in ob.modifiers if m.type == 'FLUID'
                    and m.domain_settings and m.domain_settings.domain_type == 'GAS'), None)
        # Blender 5.3 also exposes the tessellated mesh of a curve or
        # text object as a self-instance. to_mesh() already supplies it.
        if (inst.is_instance and ob.type == 'MESH' and inst.parent
                and inst.parent.type in {'CURVE', 'FONT', 'SURFACE'}
                and inst.parent.original == ob.original):
            continue
        # The iterator recycles its temporary object between instances.
        identity = (ob.original.as_pointer(), ob.data.as_pointer() if ob.data else None, ob.type)
        if gas or ob.type == 'VOLUME':
            key = 'density_'+str(len(geometry))
            transform = density(ob, gas, key, root, buffers, materials, warn)
            if transform is None:
                continue
            geometry[key] = dict(topology='volume', attributes=dict(density=key))
            meshes[identity] = [(key, key)]
        elif ob.type == 'CURVES':
            if identity not in meshes:
                meshes[identity] = []
                index = ob.data.attributes.get('material_index')
                slots = (array(index.data, 'value', dtype=np.int32) if index else
                         np.zeros(len(ob.data.curves), np.int32))
                for slot in np.unique(slots):
                    key = 'hair_'+str(len(geometry))
                    desc = strands(ob.data, key, root, buffers, array, slots == slot)
                    if desc:
                        geometry[key] = desc
                        meshes[identity].append((key, bind(ob, int(slot), desc['attributes'])))
        elif ob.type not in {'MESH', 'FONT', 'SURFACE', 'CURVE', 'META'}:
            warn(ob.type, 'Omitted', ob.name, fix='Convert to a mesh')
            continue
        if identity not in meshes:
            meshes[identity] = []
            mesh = ob.to_mesh()
            try:
                for slot, fields, indices in triangles(mesh, ob, checkpoint):
                    key = 'part_'+str(len(geometry))
                    attrs = {}
                    aliases = {}
                    for name, values in [*fields.items(), ('indices', indices)]:
                        if id(values) not in aliases:
                            buf = aliases[id(values)] = key+name
                            kind = 'u32' if name == 'indices' else (
                                'f32' if values.ndim == 1 else 'vec'+str(values.shape[1]))
                            filename = buf+'.bin'
                            store_asset(root/filename, np.ascontiguousarray(values), checkpoint)
                            buffers[buf] = dict(type=kind, count=len(values), file=filename)
                        if name != 'indices':
                            attrs[name] = aliases[id(values)]
                    geometry[key] = dict(attributes=attrs, indices=key+'indices')
                    meshes[identity].append((key, bind(ob, slot, attrs)))
            finally:
                ob.to_mesh_clear()
            for mod in ob.modifiers:
                if mod.type != 'PARTICLE_SYSTEM' or not mod.show_render:
                    continue
                ps = mod.particle_system
                if ps.settings.render_type != 'PATH':
                    continue
                key = 'paths_'+str(len(geometry))
                desc = particle_paths(ob, ps, key, root, buffers) if ps.settings.type == 'HAIR' else None
                if desc:
                    geometry[key] = desc
                    meshes[identity].append((key, bind(ob, ps.settings.material-1, desc['attributes'])))
                else:
                    warn('No evaluated hair paths', 'Paths omitted', ob.name, fix='Check the particle cache')
        matrix = basis_matrix(4) @ inst.matrix_world
        if gas or ob.type == 'VOLUME':
            matrix = matrix @ transform
        emit(meshes[identity], matrix, ob)
    if not geometry:
        warn('No evaluated geometry', 'Only the World is visible',
             fix='Check render visibility, simulation caches and Geometry Nodes outputs')
    doc = dict(version=2, composition=dict(space='3d'), nodes=nodes, geometry=geometry,
               buffers=buffers, materials={**materials, **writer.materials}, images=writer.images,
               programs=writer.programs, render=dict(resolution=size, duration=1,
               background='transparent' if r.film_transparent else world.background))
    layer = graph.view_layer
    if any(getattr(layer, 'use_pass_cryptomatte_'+key) for key in ('object', 'material', 'asset')):
        depth = layer.pass_cryptomatte_depth
        if depth % 2 or depth < 2 or depth > 16:
            raise Refusal('crypto_depth', 'Select an even Cryptomatte depth from 2 to 16.')
        doc['render']['cryptomatte_levels'] = depth
    checkpoint()
    store_asset(root/'shot.json', json.dumps(doc).encode(), checkpoint)
    if track_motion:
        # Compare the evaluated source sent to the session before stochastic
        # sampling. Identical adjacent frames can also be deliberate holds.
        state = root/'last-frame.json'
        files = {root/'shot.json'}
        for table in (buffers, writer.programs, writer.images):
            files.update(root/entry['file'] for entry in table.values() if 'file' in entry)
        signature = {str(path): path.stat().st_mtime_ns for path in files if path.is_file()}
        if state.exists():
            last = json.loads(state.read_text())
            if (last['scene'] == [bpy.data.filepath, sc.name] and last['frame']+1 == sc.frame_current
                    and last['signature'] == signature):
                warn('Unchanged evaluated frame', 'No exported change since the preceding frame',
                     fix='Check animation, simulation caches and whether the hold is intentional')
        store_asset(state, json.dumps(dict(scene=[bpy.data.filepath, sc.name], frame=sc.frame_current,
                                          signature=signature)).encode())
    return size, issues
