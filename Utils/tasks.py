"""Object name -> language task. No Isaac imports, so training can use it.
Order of OBJECT_NAMES must match Simulator/scene.py OBJECT_NAMES (the recorded obs/command is an index into it)."""

TEXT_TEMPLATES = {
    "object_cube_red": "red cube", "object_cube_green": "green cube", "object_cube_blue": "blue cube",
    "object_cuboid_red": "red block", "object_cuboid_green": "green block", "object_cuboid_blue": "blue block",
    "object_cylinder_red": "red cylinder", "object_cylinder_green": "green cylinder", "object_cylinder_blue": "blue cylinder",
}
OBJECT_NAMES = list(TEXT_TEMPLATES)

def task_text(object_name: str) -> str:

    return f"pick up the {TEXT_TEMPLATES[object_name]} and place it in the target bin"