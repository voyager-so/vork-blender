# SPDX-License-Identifier: GPL-3.0-or-later
"""Render-time curve and density buffers. Local coordinates remain Z-up."""
import bpy
from mathutils import Matrix, Vector
import numpy as np
from .material_export import store_asset

def medium_program(color_grid, temperature_grid):
    fields = 'FloatGrid density; float strength; float3 color; float3 absorption; float anisotropy; float3 glow;'
    color = 'inputs.color'
    emission = 'inputs.glow'
    if color_grid:
        fields += ' VectorGrid smoke;'
        color += '*sample_grid(inputs.smoke,ctx.position)'
    if temperature_grid:
        fields += ' FloatGrid heat; float3 tint; float temperature; float intensity;'
        emission += '+inputs.tint*thermal(max(0.,sample_grid(inputs.heat,ctx.position))*inputs.temperature,inputs.intensity)'
    return f"""import vork;
import std.grid;
import std.color;
struct Inputs {{ {fields} }};
// Principled Volume uses microwatt scaling for the Stefan-Boltzmann
// radiance (Cycles, kernel/svm/closure.h, Apache-2.0).
float3 thermal(float kelvin, float intensity) {{
    if (kelvin <= 0.) return float3(0.);
    float square = kelvin*kelvin;
    float radiance = (5.670374419e-14 / 3.14159265) * lerp(1., square*square, intensity);
    return blackbody(max(800.,kelvin))*radiance;
}}
MediumCoefficients medium(MediumContext ctx, Inputs inputs) {{
    float d = max(0.,sample_grid(inputs.density,ctx.position))*inputs.strength;
    MediumCoefficients c;
    c.scattering = d*saturate({color});
    c.absorption = (d-c.scattering)*inputs.absorption;
    c.emission = {emission};
    c.anisotropy = inputs.anisotropy;
    return c;
}}
"""


def density(ob, gas, key, root, buffers, materials, warn):
    transform = Matrix.Identity(4)
    if gas is not None:
        dims = list(gas.domain_resolution)
        values = np.asarray(gas.density_grid[:], dtype='<f4')
        if gas.use_noise:
            dims = [v*gas.noise_scale for v in dims]
        if not len(values) or len(values) != np.prod(dims):
            warn('Missing gas grid', 'Omitted', ob.name, fix='Bake the domain to OpenVDB and import the cache')
            return None
        bounds = np.array(ob.bound_box)
        center = Vector((bounds.max(0)+bounds.min(0))*.5)
        half = Vector((bounds.max(0)-bounds.min(0))*.5)
        transform = Matrix.Translation(center) @ Matrix.Diagonal((*half, 1))
        filename = key+'.density.bin'
        store_asset(root/filename, values.tobytes())
        buffers[key] = dict(type='f32', file=filename, dims=dims)
    else:
        grids = ob.data.grids
        if not grids.is_loaded:
            grids.load()
        if not grids.get('density'):
            warn('No density grid', 'Omitted', ob.name, fix='Provide an OpenVDB float grid named density')
            return None
        path = bpy.path.abspath(grids.frame_filepath or ob.data.filepath, library=ob.data.library)
        buffers[key] = dict(type='f32', file=path, grid='density')
    mat = ob.active_material
    inputs = dict(density=dict(grid=key), strength=1., color=[.5]*3, absorption=[1.]*3, anisotropy=0., glow=[0.]*3)
    shader = None
    if mat and mat.node_tree:
        output = mat.node_tree.get_output_node('CYCLES')
        if output and output.inputs['Volume'].is_linked:
            shader = output.inputs['Volume'].links[0].from_node
    if shader and shader.type == 'PRINCIPLED_VOLUME':
        def value(name):
            socket = shader.inputs[name]
            if socket.is_linked:
                warn('Linked volume input', 'Socket default used', ob.name, mat.name,
                     shader.name+'.'+name, 'Use a constant input')
            return socket.default_value
        inputs.update(strength=value('Density'), color=list(value('Color')[:3]),
                      absorption=[max(0., 1.-max(0., c)**.5) for c in value('Absorption Color')[:3]],
                      anisotropy=value('Anisotropy'),
                      glow=[c*value('Emission Strength') for c in value('Emission Color')[:3]])
        def grid(name, array, kind):
            buf = key+'_'+name
            store_asset(root/(buf+'.bin'), array.astype('<f4').tobytes())
            buffers[buf] = dict(type=kind, file=buf+'.bin', dims=dims)
            inputs[name] = dict(grid=buf)
        if value('Color Attribute'):
            rgba = np.asarray(gas.color_grid[:], np.float32) if gas else np.empty(0)
            if gas and value('Color Attribute') == 'color' and rgba.size == 4*len(values):
                rgba = rgba.reshape(-1, 4)
                rgb = np.divide(rgba[:, :3], rgba[:, 3:], out=np.zeros_like(rgba[:, :3]), where=rgba[:, 3:] > 0)
                grid('smoke', rgb, 'vec3')
            else:
                warn('Unavailable smoke color', 'Constant volume color', ob.name, mat.name, 'Color Attribute')
        intensity = value('Blackbody Intensity')
        if intensity:
            attribute = value('Temperature Attribute')
            grids = {'temperature': 'temperature_grid', 'flame': 'flame_grid'}
            heat = (np.asarray(getattr(gas, grids[attribute])[:], np.float32)
                    if gas and attribute in grids else np.empty(0))
            if gas and heat.size == len(values):
                warn('Mantaflow fire', 'Flame shading and blackbody emission are approximate',
                     ob.name, mat.name, 'Temperature', 'Render fire separately and composite the result')
                grid('heat', heat, 'f32')
                inputs.update(temperature=value('Temperature'),
                              intensity=intensity, tint=list(value('Blackbody Tint')[:3]))
            else:
                warn('Unavailable temperature', 'Blackbody emission omitted', ob.name, mat.name, 'Temperature')
    warn('Volume approximation', 'Density grid with approximate extinction and emission',
         ob.name, mat.name if mat else '', fix='Compare against the baked domain in Cycles')
    materials[key] = dict(program=dict(source=medium_program('smoke' in inputs, 'heat' in inputs)), inputs=inputs)
    return transform


def strands(data, key, root, buffers, array, selection):
    offsets = array(data.curve_offset_data, 'value', dtype=np.int32)
    counts = np.diff(offsets)
    keep = (counts >= 2) & selection
    if not keep.any():
        return None
    points = np.repeat(keep, counts)
    coords = array(data.attributes['position'].data, 'vector', 3)[points]
    radius = data.attributes.get('radius')
    widths = 2*array(radius.data, 'value')[points] if radius else np.full(len(coords), .01)
    return curve_buffers(key, root, buffers, coords, widths, counts[keep])


def particle_paths(ob, ps, key, root, buffers):
    settings = ps.settings
    children = len(ps.child_particles)
    first = len(ps.particles) if children else 0
    count = children or len(ps.particles)
    if not count:
        return None
    steps = (1 << settings.render_step) + 1
    inverse = ob.matrix_world.inverted_safe()
    paths = np.asarray([[inverse @ ps.co_hair(ob, particle_no=i, step=j)
                         for j in range(steps)] for i in range(first, first+count)], dtype=np.float32)
    paths = paths[np.any(paths != paths[:, :1], axis=(1, 2))]
    if not len(paths):
        return None
    from .particle_curves import diameters
    widths = diameters(settings, np.linspace(0, 1, steps))
    if settings.use_close_tip:
        widths[-1] = 0
    return curve_buffers(key, root, buffers, paths.reshape(-1, 3), np.tile(widths, len(paths)),
                         np.full(len(paths), steps))


def curve_buffers(key, root, buffers, coords, widths, counts):
    starts = np.cumsum(counts) - counts
    lengths = np.linalg.norm(np.diff(coords, axis=0, prepend=coords[:1]), axis=1)
    lengths[starts] = 0
    distances = np.cumsum(lengths, dtype=np.float64)
    distances -= np.repeat(distances[starts], counts)
    total = np.repeat(distances[starts+counts-1], counts)
    hair = np.zeros((len(coords), 3), np.float32)
    np.divide(distances, total, out=hair[:, 2], where=total > 0)
    for suffix, kind, values in [('p', 'vec3', coords), ('w', 'f32', widths), ('n', 'u32', counts), ('c', 'vec3', hair)]:
        filename = key+suffix+'.bin'
        store_asset(root/filename, values.astype('<u4' if kind=='u32' else '<f4').tobytes())
        buffers[key+suffix] = dict(type=kind, file=filename, count=len(values))
    return dict(topology='curves', attributes={'POSITION': key+'p', '_VORK_0_HAIR_COORDINATES': key+'c'},
                widths=key+'w', curve_vertex_counts=key+'n')
