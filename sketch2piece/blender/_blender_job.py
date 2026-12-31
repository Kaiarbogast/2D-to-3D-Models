"""sketch2piece - the part that runs INSIDE Blender.

Blender starts this file itself (sketch2piece copies it to a temporary
folder first):

    blender --background --factory-startup --python-exit-code 1
            --python <this file> -- <job.json>

It imports nothing from the sketch2piece project - only Blender's own ``bpy``,
the Python standard library and numpy (which Blender ships with).

Written for Blender 3.6 LTS, 4.2 LTS, 4.5 LTS and 5.x, using only parts of
Blender's scripting interface that have been stable across those versions.
Where versions are known to differ, the newer and the older way are both
tried.

What it does, in order
    1. reads the job file named after ``--`` on the command line
    2. loads the model (points, triangles, one colour per point; millimetres,
       already Z-up with the front of the piece facing -Y)
    3. starts from an empty scene
    4. builds one object named job["name"]: smooth-shaded, the colours stored
       as the colour attribute "Col" and wired into the material
    5. sets the scene to millimetres, adds a camera that frames the piece
       from the front, slightly right and above, two sun lights and a light
       grey surrounding
    6. saves the .blend (if asked) BEFORE rendering, so a failed render does
       not lose it
    7. renders a square PNG (if asked) to exactly the requested path (by way
       of the job's temporary folder when the path contains characters that
       Blender would read as a frame number or a template)

Any failure prints one clear line starting with "sketch2piece-blender: FAILED"
and ends Blender with a non-zero exit code.  Lines starting with
"sketch2piece-blender: warning" are cosmetic steps that were skipped.
"""

import json
import math
import os
import shutil
import sys
import traceback

PREFIX = "sketch2piece-blender: "

COLOR_ATTRIBUTE = "Col"
ROUGHNESS = 0.6

# Where the camera stands, seen from the piece: in front of it (-Y), turned
# toward the viewer's right (+X) and raised (+Z).
CAMERA_AZIMUTH_DEG = 22.0
CAMERA_ELEVATION_DEG = 14.0
CAMERA_LENS_MM = 70.0
CAMERA_SENSOR_MM = 36.0
FRAME_MARGIN = 1.15

# name, azimuth, elevation (where the light comes FROM, same angles as the
# camera), strength
KEY_LIGHT = ("Key light", 40.0, 50.0, 1.3)
FILL_LIGHT = ("Fill light", -55.0, 12.0, 0.35)
SUN_SOFTNESS_DEG = 8.0

WORLD_GREY = 0.6
CYCLES_SAMPLES = 48
RENDER_ENGINES = ("CYCLES", "BLENDER_EEVEE_NEXT", "BLENDER_EEVEE")


# --------------------------------------------------------------------------
# small helpers without Blender in them
# --------------------------------------------------------------------------


def say(text):
    """Print one line for the log, at once (so it stays in order with
    Blender's own output).  Never fails: a line that the console cannot
    show (unusual characters in a file name) is printed in plain ASCII."""
    line = PREFIX + str(text)
    try:
        print(line)
    except Exception:
        try:
            print(line.encode("ascii", "backslashreplace").decode("ascii"))
        except Exception:
            pass
    try:
        sys.stdout.flush()
    except Exception:
        pass


def warn(what, error):
    """Report a cosmetic step that did not work; the job carries on."""
    say("warning: %s (%s: %s)" % (what, type(error).__name__, error))


def cosmetic(what, function, *args):
    """Run a nice-to-have step.  If it fails, say so and carry on."""
    try:
        return function(*args)
    except Exception as error:
        warn("could not " + what, error)
        return None


def has_content(path):
    """True when ``path`` is a file with something in it."""
    try:
        return os.path.isfile(path) and os.path.getsize(path) > 0
    except OSError:
        return False


def read_job(argv):
    """The job description, checked.

    ``argv`` is the whole command line; the job file is the first argument
    after ``--``.  Raises ValueError with a plain explanation when the file
    is missing from the command line or does not hold a usable job.
    """
    arguments = list(argv)
    if "--" not in arguments:
        raise ValueError("no job file was given (expected '-- <job.json>' at the end of the command line)")
    after = arguments[arguments.index("--") + 1 :]
    if not after:
        raise ValueError("no job file was given after '--'")
    with open(after[0], "r", encoding="utf-8") as handle:
        job = json.load(handle)
    if not isinstance(job, dict):
        raise ValueError("the job file does not hold a JSON object")

    mesh = job.get("mesh")
    if not isinstance(mesh, str) or not mesh:
        raise ValueError("the job file names no model file ('mesh')")

    outputs = {}
    for key in ("blend", "render"):
        value = job.get(key)
        if value is not None and (not isinstance(value, str) or not value):
            raise ValueError("the job file's '%s' must be a file path or null" % key)
        outputs[key] = value

    size = job.get("render_size", 800)
    if isinstance(size, bool) or not isinstance(size, int) or not 16 <= size <= 16384:
        raise ValueError("the job file's 'render_size' must be a whole number of pixels")

    name = job.get("name", "piece")
    if not isinstance(name, str) or not name:
        raise ValueError("the job file's 'name' must be text")

    return {
        "mesh": mesh,
        "blend": outputs["blend"],
        "render": outputs["render"],
        "render_size": size,
        "name": name,
    }


def load_model(path):
    """(points float32 (N, 3), triangles int32 (M, 3), colours uint8 (N, 3))
    from the .npz file, checked so that a damaged file gives a clear message
    instead of a broken mesh."""
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        points = np.ascontiguousarray(data["vertices"], dtype=np.float32)
        triangles = np.ascontiguousarray(data["faces"], dtype=np.int32)
        colors = np.ascontiguousarray(data["colors"], dtype=np.uint8)

    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
        raise ValueError("the model file's 'vertices' must be at least 3 rows of x, y, z")
    if triangles.ndim != 2 or triangles.shape[1] != 3 or len(triangles) < 1:
        raise ValueError("the model file's 'faces' must be at least 1 row of 3 point numbers")
    if colors.shape != points.shape:
        raise ValueError("the model file needs exactly one colour per point")
    if not np.isfinite(points).all():
        raise ValueError("the model file contains a point that is not a number")
    if int(triangles.min()) < 0 or int(triangles.max()) >= len(points):
        raise ValueError("the model file has a triangle that uses a point that does not exist")
    return points, triangles, colors


def linear_rgba(colors):
    """Colours as Blender stores them: uint8 sRGB (N, 3) -> float32 (N, 4)
    red, green, blue in LINEAR light plus alpha 1 (standard sRGB curve)."""
    import numpy as np

    level = np.arange(256, dtype=np.float64) / 255.0
    table = np.where(level <= 0.04045, level / 12.92, ((level + 0.055) / 1.055) ** 2.4)
    rgba = np.ones((len(colors), 4), dtype=np.float32)
    rgba[:, :3] = table.astype(np.float32)[colors]
    return rgba


def direction_from_piece(azimuth_deg, elevation_deg):
    """Unit vector pointing from the piece toward someone standing in front
    of it (-Y), moved ``azimuth_deg`` toward their right (+X) and raised by
    ``elevation_deg`` (+Z)."""
    azimuth = math.radians(azimuth_deg)
    elevation = math.radians(elevation_deg)
    return (
        math.sin(azimuth) * math.cos(elevation),
        -math.cos(azimuth) * math.cos(elevation),
        math.sin(elevation),
    )


def aim_rotation(direction):
    """XYZ Euler angles (radians) that make a camera or sun lamp - both look
    along their own -Z axis with +Y up - look along ``direction`` (a unit
    vector that is not straight up or down), staying upright."""
    x, y, z = direction
    tilt = math.acos(max(-1.0, min(1.0, -z)))
    turn = math.atan2(-x, y)
    return (tilt, 0.0, turn)


def camera_distance(half_size, forward, half_angle, margin):
    """How far back from the centre of a box the camera must stand so that
    the whole box is in the picture.

    half_size   half the box's size along x, y, z
    forward     unit vector the camera looks along
    half_angle  half the camera's opening angle, in radians
    margin      1.0 = touching the edges of the picture, larger = more room
    """
    fx, fy, fz = forward
    flat = math.hypot(fx, fy) or 1.0
    right = (fy / flat, -fx / flat, 0.0)  # forward x up-axis, level
    up = (
        right[1] * fz - right[2] * fy,
        right[2] * fx - right[0] * fz,
        right[0] * fy - right[1] * fx,
    )
    spread = math.tan(half_angle)
    needed = 0.0
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                corner = (sx * half_size[0], sy * half_size[1], sz * half_size[2])
                depth = corner[0] * fx + corner[1] * fy + corner[2] * fz
                sideways = abs(corner[0] * right[0] + corner[1] * right[1] + corner[2] * right[2])
                upward = abs(corner[0] * up[0] + corner[1] * up[1] + corner[2] * up[2])
                needed = max(needed, max(sideways, upward) / spread - depth)
    return needed * margin


# --------------------------------------------------------------------------
# the steps inside Blender
# --------------------------------------------------------------------------


def empty_scene(bpy):
    """Start from nothing and return the scene to build in."""
    try:
        bpy.ops.wm.read_factory_settings(use_empty=True)
    except Exception as error:
        warn("could not load Blender's empty start file; clearing the scene by hand", error)
    for leftover in list(bpy.data.objects):
        bpy.data.objects.remove(leftover, do_unlink=True)

    scene = bpy.context.scene
    if scene is None:
        scene = bpy.data.scenes[0] if len(bpy.data.scenes) else bpy.data.scenes.new("Scene")
        try:
            bpy.context.window.scene = scene
        except Exception as error:
            warn("could not make the scene the active one", error)
    return scene


def find_node(tree, kind, type_name):
    """The first node of this kind in a node tree, made if there is none."""
    for node in tree.nodes:
        if node.type == kind:
            return node
    return tree.nodes.new(type_name)


def build_material(bpy, name, attribute_name):
    """A material whose base colour comes from the colour attribute."""
    material = bpy.data.materials.new(name)
    try:
        material.use_nodes = True  # needed up to Blender 4.x, always on in 5.x
    except Exception:
        pass
    tree = material.node_tree
    if tree is None:
        raise RuntimeError("Blender did not give the material a node tree")

    shader = find_node(tree, "BSDF_PRINCIPLED", "ShaderNodeBsdfPrincipled")
    output = find_node(tree, "OUTPUT_MATERIAL", "ShaderNodeOutputMaterial")
    if not output.inputs[0].is_linked:
        tree.links.new(shader.outputs[0], output.inputs[0])

    try:
        source = tree.nodes.new("ShaderNodeAttribute")
        source.attribute_name = attribute_name
    except Exception as error:
        warn("could not use an Attribute node; using a Color Attribute node instead", error)
        source = tree.nodes.new("ShaderNodeVertexColor")
        source.layer_name = attribute_name
    tree.links.new(source.outputs["Color"], shader.inputs["Base Color"])

    try:
        shader.inputs["Roughness"].default_value = ROUGHNESS
    except Exception as error:
        warn("could not set the roughness", error)
    try:
        source.location = (shader.location[0] - 260.0, shader.location[1])
    except Exception:
        pass
    return material


def build_piece(bpy, scene, name, points, triangles, colors):
    """The object itself: mesh, smooth shading, colours, material."""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points.tolist(), [], triangles.tolist())
    mesh.update()
    if len(mesh.vertices) != len(points) or len(mesh.polygons) != len(triangles):
        raise RuntimeError(
            "Blender built %d points and %d faces where %d and %d were expected"
            % (len(mesh.vertices), len(mesh.polygons), len(points), len(triangles))
        )

    # smooth shading (before the colours are added, so nothing shifts under them)
    try:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    except Exception as error:
        warn("could not mark the faces smooth one by one; using shade_smooth instead", error)
        mesh.shade_smooth()

    # colours: one per point, linear light
    try:
        layer = mesh.color_attributes.new(name=COLOR_ATTRIBUTE, type="FLOAT_COLOR", domain="POINT")
    except Exception as error:
        warn("could not add a colour attribute the usual way; using a generic attribute", error)
        layer = mesh.attributes.new(name=COLOR_ATTRIBUTE, type="FLOAT_COLOR", domain="POINT")
    attribute_name = layer.name
    if len(layer.data) != len(points):
        raise RuntimeError("the colour attribute has %d entries for %d points" % (len(layer.data), len(points)))
    values = linear_rgba(colors).reshape(-1)
    try:
        layer.data.foreach_set("color", values)
    except Exception:
        layer.data.foreach_set("color", values.tolist())
    try:
        mesh.color_attributes.active_color = mesh.color_attributes[attribute_name]
        mesh.color_attributes.render_color_index = mesh.color_attributes.find(attribute_name)
    except Exception as error:
        warn("could not mark the colour attribute as the active one", error)
    mesh.update()

    mesh.materials.append(build_material(bpy, name, attribute_name))

    piece = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(piece)
    if piece.name != name:
        say("warning: Blender named the object %r instead of %r" % (piece.name, name))
    try:
        piece.select_set(True)
        bpy.context.view_layer.objects.active = piece
    except Exception:
        pass
    return piece


def set_units(scene):
    """Millimetres: one Blender unit is one millimetre."""
    units = scene.unit_settings
    units.system = "METRIC"
    units.scale_length = 0.001
    units.length_unit = "MILLIMETERS"


def add_camera(bpy, scene, centre, half_size):
    """A camera in front of the piece, slightly right and above, framing it."""
    data = bpy.data.cameras.new("Camera")
    data.lens = CAMERA_LENS_MM
    data.sensor_width = CAMERA_SENSOR_MM
    half_angle = math.atan(CAMERA_SENSOR_MM / (2.0 * CAMERA_LENS_MM))

    toward_camera = direction_from_piece(CAMERA_AZIMUTH_DEG, CAMERA_ELEVATION_DEG)
    forward = (-toward_camera[0], -toward_camera[1], -toward_camera[2])
    reach = math.sqrt(half_size[0] ** 2 + half_size[1] ** 2 + half_size[2] ** 2)
    distance = max(camera_distance(half_size, forward, half_angle, FRAME_MARGIN), 1e-3)

    # generous limits: the scene is measured in millimetres
    data.clip_start = max(distance * 0.01, 1e-4)
    data.clip_end = distance * 100.0 + reach * 10.0 + 1000.0

    camera = bpy.data.objects.new("Camera", data)
    scene.collection.objects.link(camera)
    camera.location = (
        centre[0] + toward_camera[0] * distance,
        centre[1] + toward_camera[1] * distance,
        centre[2] + toward_camera[2] * distance,
    )
    camera.rotation_euler = aim_rotation(forward)
    scene.camera = camera
    return camera


def add_sun(bpy, scene, centre, reach, name, azimuth_deg, elevation_deg, strength):
    """A sun lamp shining on the piece from the given side.  (A sun's
    brightness does not depend on distance, so it suits any piece size.)"""
    data = bpy.data.lights.new(name=name, type="SUN")
    data.energy = strength
    try:
        data.angle = math.radians(SUN_SOFTNESS_DEG)  # softer shadow edges
    except Exception as error:
        warn("could not soften the shadows of '%s'" % name, error)

    from_piece = direction_from_piece(azimuth_deg, elevation_deg)
    lamp = bpy.data.objects.new(name, data)
    scene.collection.objects.link(lamp)
    away = max(reach, 1.0) * 3.0
    lamp.location = (
        centre[0] + from_piece[0] * away,
        centre[1] + from_piece[1] * away,
        centre[2] + from_piece[2] * away,
    )
    lamp.rotation_euler = aim_rotation((-from_piece[0], -from_piece[1], -from_piece[2]))
    return lamp


def set_world(bpy, scene):
    """A plain light grey surrounding (it is also the soft fill light)."""
    world = scene.world
    if world is None:
        world = bpy.data.worlds.new("World")
        scene.world = world
    grey = (WORLD_GREY, WORLD_GREY, WORLD_GREY, 1.0)
    try:
        world.color = grey[:3]
    except Exception:
        pass
    try:
        world.use_nodes = True  # needed up to Blender 4.x, always on in 5.x
    except Exception:
        pass
    tree = world.node_tree
    if tree is None:
        return
    background = find_node(tree, "BACKGROUND", "ShaderNodeBackground")
    output = find_node(tree, "OUTPUT_WORLD", "ShaderNodeOutputWorld")
    if not output.inputs[0].is_linked:
        tree.links.new(background.outputs[0], output.inputs[0])
    background.inputs[0].default_value = grey
    background.inputs[1].default_value = 1.0


def prepare_viewports(bpy, scene, centre, reach):
    """So that opening the .blend shows the piece in its colours straight
    away (not grey, not far too close).  Every 3D view is tried on its own;
    the last problem, if any, is reported once."""
    problem = None
    try:
        scene.display.shading.color_type = "VERTEX"
    except Exception as error:
        problem = error
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type != "VIEW_3D":
                continue
            for space in area.spaces:
                if space.type != "VIEW_3D":
                    continue
                try:
                    space.shading.color_type = "VERTEX"
                    view = getattr(space, "region_3d", None)
                    if view is not None:
                        view.view_location = centre
                        view.view_distance = max(reach, 1.0) * 4.0
                except Exception as error:
                    problem = error
    if problem is not None:
        raise problem


def set_render(scene, size):
    """Render engine, picture size and file type."""
    render = scene.render

    engine = None
    for candidate in RENDER_ENGINES:
        try:
            render.engine = candidate
        except Exception:
            continue
        engine = candidate
        break
    if engine is None:
        say("warning: none of %s is available; keeping the render engine '%s'" % (", ".join(RENDER_ENGINES), render.engine))
    elif engine == "CYCLES":
        # the processor, not the graphics card: works on every machine
        for attribute, value in (("device", "CPU"), ("samples", CYCLES_SAMPLES)):
            try:
                setattr(scene.cycles, attribute, value)
            except Exception as error:
                warn("could not set Cycles '%s'" % attribute, error)
    else:
        say("warning: Cycles is not available; rendering with '%s'" % engine)

    render.resolution_x = size
    render.resolution_y = size
    render.resolution_percentage = 100

    settings = render.image_settings
    try:
        settings.media_type = "IMAGE"  # exists from Blender 5.0 on
    except Exception:
        pass
    settings.file_format = "PNG"
    for owner, attribute, value in (
        (settings, "color_mode", "RGB"),
        (settings, "color_depth", "8"),
        (render, "use_file_extension", True),
        (scene.view_settings, "view_transform", "Standard"),  # keep the sketch's colours
    ):
        try:
            setattr(owner, attribute, value)
        except Exception as error:
            warn("could not set '%s'" % attribute, error)
    return engine


def save_blend(bpy, path):
    """Save the scene as a .blend at exactly ``path``."""
    bpy.ops.wm.save_as_mainfile(filepath=path, check_existing=False)
    if not has_content(path):
        raise RuntimeError("Blender reported saving, but no file appeared at %s" % path)


def render_picture(bpy, scene, path, scratch_folder):
    """Render and make sure the PNG ends up at exactly ``path``.

    Blender gives a few characters in a render path a meaning of its own
    ('#' = frame number, '{...}' = a template from Blender 4.5 on, a leading
    '//' = next to the .blend).  A path containing any of them is therefore
    rendered into ``scratch_folder`` (the job's private temporary folder) and
    copied to its real place afterwards.
    """
    literal = not path.startswith("//") and not any(mark in path for mark in "#{}")
    target = path if literal else os.path.join(scratch_folder, "render.png")
    scene.render.filepath = target
    bpy.ops.render.render(write_still=True)

    if not has_content(target):
        # Blender may have added an extension or a frame number of its own
        for other in (target + ".png", os.path.splitext(target)[0] + "0001.png"):
            if has_content(other):
                os.replace(other, target)
                break
    if target != path and has_content(target):
        shutil.copyfile(target, path)
    if not has_content(path):
        say("the render is not at the requested path; saving the render result directly")
        image = bpy.data.images.get("Render Result")
        if image is None:
            raise RuntimeError("Blender rendered but kept no picture")
        image.save_render(filepath=path, scene=scene)
    if not has_content(path):
        raise RuntimeError("Blender rendered, but no picture appeared at %s" % path)


def main():
    """Do the whole job described by the file named after ``--``.  Raises on
    any failure; the caller at the bottom of this file turns that into a
    clear last line and a non-zero exit code."""
    job = read_job(sys.argv)
    points, triangles, colors = load_model(job["mesh"])

    import bpy

    say(
        "Blender %s - '%s': %d points, %d triangles"
        % (getattr(bpy.app, "version_string", "?"), job["name"], len(points), len(triangles))
    )

    low = points.min(axis=0)
    high = points.max(axis=0)
    centre = tuple(float(value) for value in (low + high) / 2.0)
    half_size = tuple(max(float(value), 1e-3) for value in (high - low) / 2.0)
    reach = math.sqrt(sum(value * value for value in half_size))

    scene = empty_scene(bpy)
    build_piece(bpy, scene, job["name"], points, triangles, colors)
    cosmetic("set the scene to millimetres", set_units, scene)
    add_camera(bpy, scene, centre, half_size)
    for name, azimuth, elevation, strength in (KEY_LIGHT, FILL_LIGHT):
        add_sun(bpy, scene, centre, reach, name, azimuth, elevation, strength)
    cosmetic("set up the grey surrounding", set_world, bpy, scene)
    cosmetic("set up every 3D view to show the piece in colour", prepare_viewports, bpy, scene, centre, reach)
    engine = set_render(scene, job["render_size"])

    if job["blend"]:
        save_blend(bpy, job["blend"])
        say("saved %s" % job["blend"])
    if job["render"]:
        say("rendering %d x %d pixels with %s" % (job["render_size"], job["render_size"], engine or "the default engine"))
        render_picture(bpy, scene, job["render"], os.path.dirname(os.path.abspath(job["mesh"])))
        say("rendered %s" % job["render"])
    say("finished")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException as problem:  # every failure must end Blender with an error code
        try:
            traceback.print_exc(file=sys.stdout)
        except Exception:
            pass
        say("FAILED: %s: %s" % (type(problem).__name__, problem))
        try:
            sys.stderr.flush()
        except Exception:
            pass
        sys.exit(1)
