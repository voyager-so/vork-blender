<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# vork for Blender

An early version for Blender 5.2 LTS and 5.3. Render a still or an image sequence with
Blender cameras, evaluated meshes, lights, materials and baked simulations.
Blender handles compositing, display transforms and saving your output.
Check one frame before starting an animation.

## Install

1. In Preferences, open Add-ons, choose **Install from Disk** and select
   `vork_blender.zip`. Enable **vork**. Keep the ZIP intact.
2. In Render Properties choose **vork**. If you already have vork 0.9.11,
   the add-on looks on PATH and in the default user installation directory.
   An explicit `VORK_BIN` takes priority. Use an absolute path to the executable.
3. To get a private copy choose **Install vork for this user**. Confirm only
   if you want the official GitHub release and setup downloads, which can
   include GPU caches and OpenVDB. Setup checks the GPU and prepares shaders.
   Watch the status bar. Esc cancels. The version must be available upstream.
   Offline, transfer a verified archive from another machine, unpack it and
   point `VORK_BIN` at the executable before starting Blender.
4. Select **Check vork scene** and review the warnings.
5. Render with F12. Try a small resolution first. In the viewport use Material Preview.
   Rendered view displays a hint.

To revert, choose your previous engine, disable the add-on and remove it
through Preferences. The private copy lives in
`~/.local/share/vork-blender/0.9.11`. After closing Blender and allowing
five minutes for idle sessions to exit, move that directory aside to go back
to your system installation. Your system installation is never replaced.

The renderer targets Apple Silicon on macOS 15+, x64 Windows with a recent
NVIDIA Vulkan driver, and x64 Linux with NVIDIA Vulkan or AMD Mesa RADV.
Vulkan requires ray queries and storage buffer arrays. Linux also requires
glibc 2.35+ and libstdc++ with GLIBCXX_3.4.30. These are renderer requirements.
Earlier builds were tested with Blender 5.2.6 and 5.3.0 on Linux, macOS and Windows.

The GPU budget in Render Properties is in MiB. Zero lets vork use device
headroom. Driver and third-party allocations can exceed the budget.
A changed budget starts a new session. Let the old one expire before testing
under tight memory pressure.

## Agents

With the installed add-on enabled, run this in Blender's Python environment.

```python
import bpy
s = bpy.context.scene
s.render.engine = 'VORK'
bpy.ops.vork.check()
s.cycles.samples = 8
s.render.filepath = '//frames/shot-'
s.render.image_settings.file_format = 'PNG'
s.render.use_overwrite = False
s.render.use_placeholder = False
bpy.ops.render.render(animation=True)
```

For a still call `bpy.ops.render.render(write_still=True)`. For recovery,
use an image sequence in a dedicated directory with Overwrite and Placeholders
off. Check the last file after interruption, move any partial frame aside and
restart Render Animation. Blender skips existing files. Use a fresh directory
after editing the scene. This does not recover partially written movie files.

## Before the film

Read `~/.cache/vork-blender/check.json` or the printed VORK_CHECK array.
Each entry has a stable machine-readable `code` such as `missing_image`,
`missing_camera` or `compositor_pass`. Read `reason` for details. It identifies the object, material and node when known, the reason,
the visible effect and a suggested alternative. Empty names mean the diagnostic
applies more broadly or the translator could not identify the source. The operator
uses the viewport graph. Each render refreshes the report from the render graph,
so check a still at the frame of interest with render modifiers enabled.
An empty array cannot certify fidelity. Inspect the actual picture, especially
when external fonts, simulation caches or images might be missing.

Blender owns the frame range, file encoding, display transform and compositor.
Combined is scene-linear. Depth, world-space Normal and Diffuse Color
are optional. With motion blur these auxiliary passes use the last shutter
sample. Cryptomatte uses exported identifiers. Check the multilayer EXR before relying on
it, especially across topology changes. View layers respect collection exclusions. Material overrides are unsupported.
Disable stereo. Render regions crop the full camera result and save no GPU work.

For procedural textures, the closest tested settings are Wave bands, 3D
Noise fBM (Factor and Color), and 3D Voronoi F1 and F2 with Euclidean
distance and zero detail. Other modes, channel seeds and texture filtering
can differ. Bake critical inputs to images. Hair and particle paths use
tube geometry with the assigned material. Baked gas can supply color and
temperature grids to a Principled Volume. For Mantaflow fire, bake the gas
domain and set Temperature Attribute to `temperature`. The `flame` attribute
selects the raw flame field instead. Extinction and blackbody emission are
approximate. External OpenVDB uses density only. Directional skies and
mixed backgrounds can require a separate Blender process to sample the
World into an EXR. Animated drivers and ray-dependent shading may differ. Motion blur samples
four equally spaced times within the shutter, rounding samples per time up.
Use a flat shutter. Stateful solvers may need baked subframes.

## Iteration

Set a low resolution percentage and a small Cycles sample count, turn off
denoising for diagnostics and render the same frame again after an edit.
The helper keeps one `vork session` alive for five idle minutes. An unchanged
frame should report `reused` on open. Each frame still evaluates and compares
mesh and material data on the CPU. The session reads changed files from the
cache. Position, normal, UV, named attribute and index buffers are written
independently. VORK_TIMING reports export, session and EXR readback seconds.
An unchanged frame warning can also indicate a deliberate hold. Use a separate short private `VORK_BLENDER_CACHE` directory for each
concurrent job or when changing the vork installation or GPU. The directory
contains source assets, reports and a worker log. Keep it private.


## Maintainer checks
