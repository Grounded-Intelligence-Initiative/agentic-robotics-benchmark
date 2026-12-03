"""Open a native slider panel and live MuJoCo view for the Mobile FR3 Duo."""

from pathlib import Path
from time import perf_counter

import glfw
import mujoco
import numpy as np
from imgui_bundle import imgui
from imgui_bundle.python_backends.glfw_backend import GlfwRenderer
from OpenGL import GL

from mujoco_robot import HOME, LIFT_LIMIT, OPEN_WIDTH, SIDES
from mujoco_scene import CurtainScene


TITLE = "Mobile FR3 Duo | MuJoCo"
DESIGN_SIZE = (1440, 900)
MIN_SIZE = (920, 585)
BACKGROUND = (.045, .062, .081, 1.)
MUTED = (.61, .70, .78, 1.)
ACCENT = (.44, .86, .86, 1.)
PANEL_FLAGS = (imgui.WindowFlags_.no_decoration | imgui.WindowFlags_.no_move
               | imgui.WindowFlags_.no_saved_settings)


def configure_style():
    imgui.style_colors_dark()
    fonts = imgui.get_io().fonts
    font_path = Path("/usr/share/fonts/opentype/inter/Inter-Regular.otf")
    if font_path.is_file():
        fonts.add_font_from_file_ttf(str(font_path), 17.)
    else:
        fonts.add_font_default_vector()
    style = imgui.get_style()
    style.font_size_base = 17.
    for component, color in (
        (imgui.Col_.window_bg, (.077, .109, .144, 1.)),
        (imgui.Col_.border, (.16, .23, .29, 1.)),
        (imgui.Col_.text, (.91, .95, .98, 1.)),
        (imgui.Col_.frame_bg, (.123, .181, .233, 1.)),
        (imgui.Col_.frame_bg_hovered, (.16, .26, .31, 1.)),
        (imgui.Col_.frame_bg_active, (.18, .30, .36, 1.)),
        (imgui.Col_.slider_grab, (.39, .72, .74, 1.)),
        (imgui.Col_.slider_grab_active, ACCENT),
        (imgui.Col_.button, (.15, .25, .32, 1.)),
        (imgui.Col_.button_hovered, (.19, .34, .41, 1.)),
    ):
        style.set_color_(component, color)


def resize_style(scale):
    style = imgui.get_style()
    style.font_scale_main = scale
    style.window_padding = (17 * scale, 14 * scale)
    style.frame_padding = (7 * scale, 4 * scale)
    style.item_spacing = (9 * scale, 5 * scale)
    style.window_rounding = 8 * scale
    style.frame_rounding = 4 * scale
    style.grab_rounding = 3 * scale
    style.grab_min_size = 9 * scale


class RobotPanel:
    def __init__(self, robot):
        self.robot = robot
        self.lift = 0.
        self.twist = [0.] * 3
        self.max_twist = robot.base_velocity_limits()
        self.angles = {side: np.rad2deg(HOME) for side in SIDES}
        self.limits = {side: np.rad2deg(robot.arm_limits(side)) for side in SIDES}
        self.jaws = {side: OPEN_WIDTH * 1000 for side in SIDES}

    def slider(self, label, value, bounds, actual, fmt):
        imgui.align_text_to_frame_padding()
        imgui.text(label)
        imgui.same_line(self.scale * 126)
        imgui.set_next_item_width(self.scale * 220)
        changed, target = imgui.slider_float(f"##{label}", value, *bounds, fmt,
                                             flags=imgui.SliderFlags_.always_clamp)
        imgui.same_line()
        imgui.text_colored(MUTED, fmt % actual)
        return target if changed else value

    def section(self, name):
        imgui.spacing()
        imgui.text_colored(ACCENT, name)
        imgui.separator()

    def draw(self, margin, width, height, scale):
        self.scale = scale
        measured = self.robot.state()
        imgui.set_next_window_pos((margin, margin))
        imgui.set_next_window_size((width, height))
        imgui.begin("##robot-controls", flags=PANEL_FLAGS)
        imgui.push_font(None, 25)
        imgui.text("Robot controls")
        imgui.pop_font()
        imgui.text_colored(MUTED, "Actuator")
        imgui.same_line(scale * 126)
        imgui.text_colored(MUTED, "Target")
        imgui.same_line(scale * 355)
        imgui.text_colored(MUTED, "Actual")

        self.section("Base and lift")
        lift = self.slider("Lift", self.lift, (0., LIFT_LIMIT), measured["lift_height_m"], "%.3f m")
        if lift != self.lift:
            self.lift = lift
            self.robot.set_lift(lift)
        twist = [
            self.slider(label, value, (0., limit), actual, fmt)
            for label, value, limit, actual, fmt in zip(
                ("vx  Forward", "vy  Left", "w   Yaw"), self.twist, self.max_twist,
                measured["base_velocity"], ("%.3f m/s", "%.3f m/s", "%.3f rad/s"),
            )
        ]
        if imgui.button("Stop base"):
            twist = [0.] * 3
        if twist != self.twist:
            self.twist = twist
            self.robot.set_base_velocity(*twist)

        for side in SIDES:
            imgui.push_id(side)
            self.section(f"{side.title()} arm")
            angles = [
                self.slider(f"Joint {i}", value, tuple(bounds), actual, "%.1f°")
                for i, (value, bounds, actual) in enumerate(
                    zip(self.angles[side], self.limits[side], np.rad2deg(measured["arm_q_rad"][side])), 1,
                )
            ]
            if not np.array_equal(angles, self.angles[side]):
                self.angles[side] = angles
                self.robot.set_arm(side, np.deg2rad(angles))
            jaw = self.slider("Gripper", self.jaws[side], (0., OPEN_WIDTH * 1000),
                              measured["gripper_opening_m"][side] * 1000, "%.1f mm")
            if jaw != self.jaws[side]:
                self.jaws[side] = jaw
                self.robot.set_gripper(side, jaw / 1000)
            imgui.pop_id()
        imgui.end()


def draw_view(env, view, camera, options, renderer, rect, window_size, framebuffer):
    x, y, width, height = rect
    sx, sy = np.asarray(framebuffer) / window_size
    viewport = mujoco.MjrRect(round(x * sx), framebuffer[1] - round((y + height) * sy),
                              round((x + width) * sx) - round(x * sx),
                              round((y + height) * sy) - round(y * sy))
    mujoco.mjv_updateScene(env.model, env.data, options, None, camera, mujoco.mjtCatBit.mjCAT_ALL, view)
    mujoco.mjr_render(viewport, view, renderer)


def run(window, backend, env, renderer):
    panel = RobotPanel(env.robot)
    model, data = env.model, env.data
    view = mujoco.MjvScene(model, maxgeom=model.ngeom + 500)
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    camera = mujoco.MjvCamera()
    camera.lookat[:] = (-.56, -.65, .74)
    camera.distance = 3.35
    camera.azimuth, camera.elevation = 32., -23.
    previous = clock_start = perf_counter()
    last_sim_time = debt = rate = 0.
    timestep = model.opt.timestep
    current_size = None
    while not glfw.window_should_close(window):
        glfw.poll_events()
        size = glfw.get_window_size(window)
        framebuffer = glfw.get_framebuffer_size(window)
        if min(*size, *framebuffer) == 0 or glfw.get_window_attrib(window, glfw.ICONIFIED):
            glfw.wait_events_timeout(.1)
            previous = clock_start = perf_counter()
            last_sim_time, debt = data.time, 0.
            continue
        if size != current_size:
            scale = min(size[0] / DESIGN_SIZE[0], size[1] / DESIGN_SIZE[1])
            resize_style(scale)
            current_size = size
        margin = round(16 * scale)
        panel_width = round(458 * scale)
        x, y = panel_width + 2 * margin, round(55 * scale)
        view_rect = (x, y, size[0] - x - margin, size[1] - y - round(38 * scale))
        backend.process_inputs()
        imgui.new_frame()
        panel.draw(margin, panel_width, size[1] - 2 * margin, scale)

        io = imgui.get_io()
        mx, my = io.mouse_pos
        if x <= mx < x + view_rect[2] and y <= my < y + view_rect[3] and not io.want_capture_mouse:
            dx, dy = np.asarray(tuple(io.mouse_delta)) / view_rect[3]
            if imgui.is_mouse_dragging(imgui.MouseButton_.left):
                mujoco.mjv_moveCamera(model, mujoco.mjtMouse.mjMOUSE_ROTATE_V, dx, dy, camera)
            if imgui.is_mouse_dragging(imgui.MouseButton_.right):
                mujoco.mjv_moveCamera(model, mujoco.mjtMouse.mjMOUSE_MOVE_V, dx, dy, camera)
            if io.mouse_wheel:
                mujoco.mjv_moveCamera(model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0., -.08 * io.mouse_wheel, camera)

        now = perf_counter()
        debt = min(.055, debt + now - previous)
        previous = now
        # Keep the window responsive when a contact-heavy step runs slower than real time.
        while debt >= timestep and perf_counter() < now + .022:
            env.step()
            debt -= timestep
        if any(warning.number for warning in data.warning):
            counts = [warning.number for warning in data.warning]
            raise RuntimeError(f"MuJoCo warning counts: {counts}")
        if now - clock_start >= 1.:
            rate = (data.time - last_sim_time) / (now - clock_start)
            clock_start, last_sim_time = now, data.time

        GL.glDisable(GL.GL_SCISSOR_TEST)
        GL.glViewport(0, 0, *framebuffer)
        GL.glClearColor(*BACKGROUND)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        draw_view(env, view, camera, options, renderer, view_rect, size, framebuffer)
        overlay = imgui.get_foreground_draw_list()
        color = imgui.color_convert_float4_to_u32(MUTED)
        overlay.add_text((x, margin + 4 * scale), color,
                         f"Simulation    {data.time:.1f} s   /   {rate:.2f}× real time")
        overlay.add_text((x, size[1] - round(27 * scale)), color,
                         "Drag to orbit    ·    Right drag to pan    ·    Scroll to zoom")
        imgui.render()
        backend.render(imgui.get_draw_data())
        glfw.swap_buffers(window)


def main():
    if not glfw.init():
        raise SystemExit("GLFW could not start. Run this program from a graphical desktop session.")
    try:
        env = CurtainScene(robot=True)
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_COMPAT_PROFILE)
        glfw.window_hint(glfw.SAMPLES, 4)
        monitor = glfw.get_primary_monitor()
        left, top, available_width, available_height = glfw.get_monitor_workarea(monitor)
        fit = min(1.5, (available_width - 48) / DESIGN_SIZE[0], (available_height - 80) / DESIGN_SIZE[1])
        width, height = (round(fit * dimension) for dimension in DESIGN_SIZE)
        window = glfw.create_window(width, height, TITLE, None, None)
        if not window:
            raise SystemExit("Could not create an OpenGL 3.3 compatibility-profile window.")
        glfw.set_window_pos(window, left + (available_width - width) // 2, top + (available_height - height) // 2)
        glfw.set_window_size_limits(window, *MIN_SIZE, glfw.DONT_CARE, glfw.DONT_CARE)
        glfw.make_context_current(window)
        glfw.swap_interval(1)
        context = imgui.create_context()
        try:
            imgui.get_io().set_ini_filename(None)
            configure_style()
            backend = GlfwRenderer(window)
            try:
                renderer = mujoco.MjrContext(env.model, mujoco.mjtFontScale.mjFONTSCALE_100)
                try:
                    mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_WINDOW, renderer)
                    glfw.focus_window(window)
                    run(window, backend, env, renderer)
                finally:
                    renderer.free()
            finally:
                backend.shutdown()
        finally:
            imgui.destroy_context(context)
    finally:
        glfw.terminate()


if __name__ == "__main__":
    main()
