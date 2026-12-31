# SPDX-License-Identifier: GPL-3.0-or-later
"""Snapshot a directional World through Cycles into a scene-linear lat-long map.

This is a bridge bake, never a fallback to an unrelated Background node. Reject
observer/ray-dependent worlds: a directional environment cannot represent them.
"""
import math


def validate(socket, seen=None):
    from .world import UnsupportedWorld
    seen = set() if seen is None else seen
    if not socket.is_linked: return
    link = socket.links[0]; node = link.from_node
    key = node.as_pointer()
    if key in seen: return
    seen.add(key)
    allowed = {'OUTPUT_WORLD', 'BACKGROUND', 'MIX_SHADER', 'ADD_SHADER', 'TEX_SKY',
               'TEX_ENVIRONMENT', 'TEX_IMAGE', 'MAPPING', 'TEX_COORD', 'RGB', 'VALUE',
               'BLACKBODY', 'MATH', 'MAP_RANGE', 'MIX', 'MIX_RGB', 'VALTORGB', 'CURVE_RGB', 'REROUTE'}
    if node.type not in allowed:
        raise UnsupportedWorld(f'World {node.name!r}.{link.from_socket.name}: {node.type} cannot be baked as a directional environment')
    if node.type == 'TEX_COORD':
        if link.from_socket.name not in ('Generated', 'Normal', 'Object') or node.object is not None:
            raise UnsupportedWorld(f'World {node.name!r}.{link.from_socket.name}: observer-dependent coordinates cannot be baked as a directional environment')
    if node.type == 'TEX_IMAGE' and node.image is None:
        raise UnsupportedWorld(f'World {node.name!r}: missing image')
    for inp in node.inputs:
        if inp.enabled: validate(inp, seen)


def bake(world, directory, *, width=2048, filename='world-baked.exr', device=None):
    """Render only World radiance; source scene, World and render settings stay intact."""
    import bpy
    from pathlib import Path
    from .world import UnsupportedWorld, WorldImport, medium
    output = world.node_tree.get_output_node('CYCLES')
    if output is None: raise UnsupportedWorld('World: no active Cycles output')
    validate(output.inputs['Surface'])
    materials = medium(output.inputs['Volume'])
    scene = bpy.data.scenes.new('vork directional World bake')
    copied_world = world.copy()
    camera_data = bpy.data.cameras.new('vork World bake camera')
    camera = bpy.data.objects.new('vork World bake camera', camera_data)
    try:
        scene.collection.objects.link(camera); scene.camera = camera
        scene.world = copied_world
        copied_output = copied_world.node_tree.get_output_node('CYCLES')
        for link in list(copied_output.inputs['Volume'].links): copied_world.node_tree.links.remove(link)
        camera_data.type = 'PANO'; camera_data.panorama_type = 'EQUIRECTANGULAR'
        # Preserve the source environment texture's lat-long orientation. The
        # directional RGB oracle checks this Z-up to Y-up boundary end to end.
        camera.rotation_euler = (math.pi/2, 0, -math.pi/2)
        scene.render.engine = 'CYCLES'
        source = bpy.context.scene
        scene.cycles.device = device or source.cycles.device
        scene.cycles.samples = 1; scene.cycles.use_adaptive_sampling = False
        scene.cycles.use_denoising = False
        scene.render.resolution_x = width; scene.render.resolution_y = width//2
        scene.render.resolution_percentage = 100
        scene.render.film_transparent = False
        scene.render.filter_size = .01
        scene.render.use_compositing = False; scene.render.use_sequencer = False
        scene.render.image_settings.file_format = 'OPEN_EXR'
        scene.render.image_settings.color_depth = '32'
        path = Path(directory).resolve()/filename
        scene.render.filepath = str(path)
        result = bpy.ops.render.render(scene=scene.name, write_still=True)
        if 'FINISHED' not in result or not path.is_file():
            raise UnsupportedWorld(f'World radiance bake did not write {filename}')
    finally:
        bpy.data.objects.remove(camera, do_unlink=True)
        bpy.data.cameras.remove(camera_data)
        bpy.data.scenes.remove(scene)
        bpy.data.worlds.remove(copied_world)
    node = dict(type='light', name='environment', shape='environment', color=[1,1,1], energy=1,
                material={'program':'std/environment_image', 'inputs':{'image':{'image':{'file':filename,'color_space':'Linear Rec.709'}}}})
    if materials: node['medium'] = 'world_medium'
    return WorldImport(None, node, 'environment', materials)


_direction_cache = {}


def isolated(world, directory, frame, cancelled=lambda: False):
    """Blender prohibits a nested render inside a RenderEngine callback."""
    import bpy
    import json
    import subprocess
    from .bridge import run_helper
    from pathlib import Path
    from .world import UnsupportedWorld, WorldImport
    output = world.node_tree.get_output_node('CYCLES')
    validate(output.inputs['Surface'])
    source = directory/'direction.blend'
    bpy.data.libraries.write(str(source), {world.original}, path_remap='ABSOLUTE')
    # The serialized World covers values, links and node settings. Animation
    # and external pixels can change without changing those bytes.
    static = (not world.original.animation_data and not world.original.node_tree.animation_data
              and not any(n.type in {'TEX_IMAGE', 'TEX_ENVIRONMENT', 'GROUP'}
                          for n in world.node_tree.nodes))
    image = directory/'world-baked.exr'
    previous = _direction_cache.pop(directory, None)
    if static:
        import hashlib
        fingerprint = hashlib.sha256(source.read_bytes()).digest()
        if previous and previous[0] == fingerprint and image.is_file():
            stat = image.stat()
            if previous[1] == (stat.st_ino, stat.st_ctime_ns, stat.st_size):
                _direction_cache[directory] = previous
                return WorldImport(**json.loads(previous[2]))
    cmd = [bpy.app.binary_path, '--background', '--factory-startup', '--disable-autoexec',
           '--threads', '4', '--python-exit-code', '1', '-P', str(Path(__file__).resolve()),
           '--', str(source), world.name, str(frame)]
    with (directory/'direction.log').open('w') as log:
        status = run_helper(cmd, cancelled, stdout=log, stderr=subprocess.STDOUT)
    if status:
        raise UnsupportedWorld('Directional World bake failed, see direction.log')
    description = (directory/'direction.json').read_text()
    if static:
        stat = image.stat()
        _direction_cache[directory] = fingerprint, (stat.st_ino, stat.st_ctime_ns, stat.st_size), description
    return WorldImport(**json.loads(description))


if __name__ == '__main__':
    import bpy
    import json
    from pathlib import Path
    import sys
    from importlib import import_module
    package = Path(__file__).resolve().parent
    sys.path.insert(0, str(package.parent))
    bake = import_module(package.name + '.world_bake').bake
    file, name, frame = sys.argv[-3:]
    with bpy.data.libraries.load(file) as (_, data):
        data.worlds = [name]
    bpy.context.scene.world = data.worlds[0]
    bpy.context.scene.frame_set(int(frame))
    result = bake(data.worlds[0], Path(file).parent, device='CPU')
    Path(file).with_suffix('.json').write_text(json.dumps(vars(result)))
