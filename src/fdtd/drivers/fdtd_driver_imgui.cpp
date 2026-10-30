/*
 * C++ file for the fdtd interactive ImGui driver.
 *
 * Copyright (C) 2026 Ivan Janevski
 *
 * fdtd-cuda  is free software; you can redistribute it and/or modify it
 * under the terms of the GNU General Public License as published by the
 * Free  Software  Foundation;  either  version 3 of the License, or (at
 * your option) any later version.
 *
 * fdtd-cuda  is  distributed  in  the  hope that it will be useful, but
 * WITHOUT   ANY   WARRANTY;   without  even  the  implied  warranty  of
 * MERCHANTABILITY  or  FITNESS  FOR  A  PARTICULAR PURPOSE. See the GNU
 * General Public License for more details.
 *
 * You  should  have  received  a copy of the GNU General Public License
 * along with fdtd-cuda; if not, see <https://www.gnu.org/licenses/>.
 */

// Function declarations.
#include "fdtd/drivers/fdtd_driver_imgui.h"

// The backend registry and the version.
#include "fdtd/TMz/fdtd_tmz_backend.h"
#include "fdtd/fdtd_version.h"

// Dear ImGui with its GLFW and OpenGL 3 backends, std::string input, and ImPlot.
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>
#include <imgui_stdlib.h>
#include <implot.h>

// GLFW, which also declares the OpenGL 1.1 calls the texture needs.
#include <GLFW/glfw3.h>

// Standard library for math, strings, errors and buffers.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Namespace for the drivers.
namespace fdtd::drivers
{
    // Helpers private to this file.
    namespace
    {
        // Width of the control panel on the right, in pixels.
        constexpr float PANEL_WIDTH = 380.0f;

        // Height of the probe plot under the field, in pixels.
        constexpr float PROBE_PLOT_HEIGHT = 220.0f;

        // Shortest stretch of stepping a rate is measured over.
        constexpr std::chrono::milliseconds RATE_WINDOW{500};

        // Width of the window when it opens, in pixels.
        constexpr int WINDOW_WIDTH = 1400;

        // Height of the window when it opens, in pixels.
        constexpr int WINDOW_HEIGHT = 900;

        // The boundaries, in the order the scene panel lists them.
        constexpr TMz::Boundary BOUNDARIES[] = {TMz::Boundary::Pec, TMz::Boundary::Pmc,
                                                TMz::Boundary::Pml};

        // Names of the boundaries as the command line spells them.
        constexpr const char *BOUNDARY_NAMES[] = {"pec", "pmc", "pml"};

        // Blend one byte from the zero colour towards the end colour.
        std::uint8_t blend(std::uint8_t from, std::uint8_t to, double t) noexcept
        {
            const double value = double(from) + (double(to) - double(from)) * t;
            return static_cast<std::uint8_t>(std::lround(value));
        }

        // Cells along y of the options: ny, or nx when ny is zero.
        std::size_t rows(const CliOptions &options) noexcept
        {
            return options.ny > 0 ? options.ny : options.nx;
        }

        // Name of a boundary as the command line spells it.
        const char *boundary_label(TMz::Boundary boundary) noexcept
        {
            for (std::size_t k = 0; k < std::size(BOUNDARIES); ++k) {
                if (BOUNDARIES[k] == boundary) {
                    return BOUNDARY_NAMES[k];
                }
            }
            return "?";
        }

        // Edit a cell count or another size; a size_t is ImGui's U64 here.
        bool input_size(const char *label, std::size_t &value)
        {
            static_assert(sizeof(std::size_t) == sizeof(ImU64));
            return ImGui::InputScalar(label, ImGuiDataType_U64, &value);
        }

        // Make the texture of an nx by ny field image, filtered to the nearest texel.
        GLuint make_texture(std::size_t nx, std::size_t ny)
        {
            GLuint texture = 0;
            glGenTextures(1, &texture);
            glBindTexture(GL_TEXTURE_2D, texture);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, static_cast<GLsizei>(nx),
                         static_cast<GLsizei>(ny), 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
            return texture;
        }

        // Copy the field image into its texture.
        void upload(GLuint texture, std::size_t nx, std::size_t ny, std::span<const Rgba> pixels)
        {
            glBindTexture(GL_TEXTURE_2D, texture);
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, static_cast<GLsizei>(nx),
                            static_cast<GLsizei>(ny), GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
        }

        // Screen position of the centre of cell (i, j) in an image drawn at origin with size.
        ImVec2 cell_centre(ImVec2 origin, ImVec2 size, const CliOptions &options, std::size_t i,
                           std::size_t j)
        {
            const double nx = double(options.nx);
            const double ny = double(rows(options));
            const double x = double(origin.x) + (double(i) + 0.5) * double(size.x) / nx;
            const double y = double(origin.y) + (ny - double(j) - 0.5) * double(size.y) / ny;
            return {float(x), float(y)};
        }

        // Outline the PML, and mark the pulses with circles and the probes with squares.
        void draw_overlay(ImVec2 origin, ImVec2 size, const CliOptions &options)
        {
            ImDrawList *drawList = ImGui::GetWindowDrawList();
            const ImU32 marker = ImGui::GetColorU32(ImGuiCol_Text);
            const ImU32 outline = ImGui::GetColorU32(ImGuiCol_TextDisabled);
            const std::size_t ny = rows(options);
            const std::size_t thickness = options.pml_thickness;
            if (options.boundary == TMz::Boundary::Pml && thickness > 0 &&
                2 * thickness < std::min(options.nx, ny)) {
                const float sx = size.x / float(options.nx);
                const float sy = size.y / float(ny);
                const ImVec2 low = {origin.x + float(thickness) * sx,
                                    origin.y + float(thickness) * sy};
                const ImVec2 high = {origin.x + float(options.nx - thickness) * sx,
                                     origin.y + float(ny - thickness) * sy};
                drawList->AddRect(low, high, outline);
            }
            const float radius = 4.0f;
            if (options.pulses.empty()) {
                drawList->AddCircle(cell_centre(origin, size, options, options.nx / 2, ny / 2),
                                    radius, marker);
            }
            for (const PulseSpec &pulse : options.pulses) {
                drawList->AddCircle(cell_centre(origin, size, options, pulse.i, pulse.j), radius,
                                    marker);
            }
            for (const ProbeSpec &probe : options.probes) {
                const ImVec2 centre = cell_centre(origin, size, options, probe.i, probe.j);
                drawList->AddRect({centre.x - radius, centre.y - radius},
                                  {centre.x + radius, centre.y + radius}, marker);
            }
        }

        // Show the cell under the mouse and its Ez.
        void draw_hover(ImVec2 origin, ImVec2 size, const ImguiDriver &driver)
        {
            const CliOptions &options = driver.running();
            const std::size_t ny = rows(options);
            const ImVec2 mouse = ImGui::GetMousePos();
            const double u = double(mouse.x - origin.x) / double(size.x);
            const double v = double(mouse.y - origin.y) / double(size.y);
            if (u < 0 || u >= 1 || v < 0 || v >= 1) {
                return;
            }
            const auto i = static_cast<std::size_t>(u * double(options.nx));
            const auto j = ny - 1 - static_cast<std::size_t>(v * double(ny));
            const double ez = double(driver.simulation().fields().ez()[j * options.nx + i]);
            ImGui::SetTooltip("i %zu, j %zu\nEz %.4g", i, j, ez);
        }

        // Draw the field image, as large as fits while keeping its aspect ratio, with its marks.
        void draw_field(const ImguiDriver &driver, GLuint texture, ImVec2 space)
        {
            const CliOptions &options = driver.running();
            const float aspect = float(options.nx) / float(rows(options));
            ImVec2 size = {space.x, space.x / aspect};
            if (size.y > space.y) {
                size = {space.y * aspect, space.y};
            }
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + (space.x - size.x) / 2);
            const ImVec2 origin = ImGui::GetCursorScreenPos();
            ImGui::Image(ImTextureRef(static_cast<ImTextureID>(texture)), size);
            draw_overlay(origin, size, options);
            if (ImGui::IsItemHovered()) {
                draw_hover(origin, size, driver);
            }
        }

        // Plot each probe's Ez against time.
        void draw_probes(const ImguiDriver &driver)
        {
            const TMz::Simulation &sim = driver.simulation();
            if (!ImPlot::BeginPlot("##probes", ImVec2(-1, PROBE_PLOT_HEIGHT))) {
                return;
            }
            ImPlot::SetupAxes("t (s)", "Ez", ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
            for (std::size_t k = 0; k < sim.probe_count(); ++k) {
                const std::vector<double> times = sim.probe_times(k);
                const std::vector<FloatType> data = sim.probe_data(k);
                const std::vector<double> values(data.begin(), data.end());
                const ProbeSpec &probe = driver.running().probes[k];
                std::ostringstream label;
                label << "probe ";
                label << k;
                label << " (";
                label << probe.i;
                label << ", ";
                label << probe.j;
                label << ")";
                ImPlot::PlotLine(label.str().c_str(), times.data(), values.data(),
                                 static_cast<int>(values.size()));
            }
            ImPlot::EndPlot();
        }

        // Play, pause, step and reset, the steps per frame and the stop step, and the progress.
        void draw_run(ImguiDriver &driver)
        {
            if (driver.state() == RunState::Playing) {
                if (ImGui::Button("Pause")) {
                    driver.set_state(RunState::Paused);
                }
            } else if (ImGui::Button("Play")) {
                driver.set_state(RunState::Playing);
            }
            ImGui::SameLine();
            if (ImGui::Button("Step")) {
                driver.step_once();
            }
            ImGui::SameLine();
            if (ImGui::Button("Reset")) {
                driver.reset();
            }
            int perFrame = static_cast<int>(driver.steps_per_frame());
            if (ImGui::SliderInt("Steps per frame", &perFrame, 1,
                                 static_cast<int>(ImguiDriver::MAX_STEPS_PER_FRAME), "%d",
                                 ImGuiSliderFlags_Logarithmic)) {
                driver.set_steps_per_frame(static_cast<std::size_t>(perFrame));
            }
            std::size_t stop = driver.stop_step();
            if (input_size("Stop at step", stop)) {
                driver.set_stop_step(stop);
            }
            const TMz::Simulation &sim = driver.simulation();
            ImGui::Text("Step %zu, t = %.4g s", sim.step_count(), sim.time());
            ImGui::Text("%.1f Mcells/s on %s", driver.cells_per_second() / 1e6,
                        std::string(TMz::backend_name(driver.running().backend)).c_str());
        }

        // Pick the backend among those built and found, without CUDA.
        void edit_backend(CliOptions &options)
        {
            const std::string current(TMz::backend_name(options.backend));
            if (!ImGui::BeginCombo("Backend", current.c_str())) {
                return;
            }
            for (const TMz::BackendType type : TMz::available_backends()) {
                if (type == TMz::BackendType::Cuda) {
                    continue;
                }
                const std::string name(TMz::backend_name(type));
                if (ImGui::Selectable(name.c_str(), type == options.backend)) {
                    options.backend = type;
                }
            }
            ImGui::EndCombo();
        }

        // Pick the boundary, with the PML settings when it is the PML.
        void edit_boundary(CliOptions &options)
        {
            if (ImGui::BeginCombo("Boundary", boundary_label(options.boundary))) {
                for (std::size_t k = 0; k < std::size(BOUNDARIES); ++k) {
                    if (ImGui::Selectable(BOUNDARY_NAMES[k], BOUNDARIES[k] == options.boundary)) {
                        options.boundary = BOUNDARIES[k];
                    }
                }
                ImGui::EndCombo();
            }
            if (options.boundary == TMz::Boundary::Pml) {
                input_size("PML thickness", options.pml_thickness);
                ImGui::InputDouble("PML order", &options.pml_order, 0, 0, "%g");
                ImGui::InputDouble("PML reflection", &options.pml_reflection, 0, 0, "%g");
            }
        }

        // Edit the pulses in a table, each with a remove button, and add one at the centre.
        void edit_pulses(CliOptions &options)
        {
            ImGui::SeparatorText("Pulses (i, j, width)");
            for (std::size_t k = 0; k < options.pulses.size(); ++k) {
                PulseSpec &pulse = options.pulses[k];
                ImGui::PushID(static_cast<int>(k));
                ImGui::SetNextItemWidth(70);
                input_size("##i", pulse.i);
                ImGui::SameLine();
                ImGui::SetNextItemWidth(70);
                input_size("##j", pulse.j);
                ImGui::SameLine();
                ImGui::SetNextItemWidth(70);
                ImGui::InputDouble("##width", &pulse.width, 0, 0, "%g");
                ImGui::SameLine();
                const bool remove = ImGui::Button("Remove");
                ImGui::PopID();
                if (remove) {
                    options.pulses.erase(options.pulses.begin() + std::ptrdiff_t(k));
                    break;
                }
            }
            if (options.pulses.empty()) {
                ImGui::TextDisabled("None: one of width 30 at the centre.");
            }
            if (ImGui::Button("Add pulse")) {
                options.pulses.push_back(
                    {.i = options.nx / 2, .j = rows(options) / 2, .width = 30});
            }
        }

        // Edit the probes in a table, each with a remove button, and add one at the centre.
        void edit_probes(CliOptions &options)
        {
            ImGui::SeparatorText("Probes (i, j)");
            for (std::size_t k = 0; k < options.probes.size(); ++k) {
                ProbeSpec &probe = options.probes[k];
                ImGui::PushID(static_cast<int>(1000 + k));
                ImGui::SetNextItemWidth(70);
                input_size("##i", probe.i);
                ImGui::SameLine();
                ImGui::SetNextItemWidth(70);
                input_size("##j", probe.j);
                ImGui::SameLine();
                const bool remove = ImGui::Button("Remove");
                ImGui::PopID();
                if (remove) {
                    options.probes.erase(options.probes.begin() + std::ptrdiff_t(k));
                    break;
                }
            }
            if (ImGui::Button("Add probe")) {
                options.probes.push_back({.i = options.nx / 2, .j = rows(options) / 2});
            }
        }

        // Edit every setting of the scene, and apply them to rebuild the run.
        void draw_scene(ImguiDriver &driver, std::string &message)
        {
            CliOptions &options = driver.edited();
            input_size("nx", options.nx);
            input_size("ny (0: nx)", options.ny);
            ImGui::InputDouble("dx (m)", &options.dx, 0, 0, "%g");
            ImGui::InputDouble("dy (m, 0: dx)", &options.dy, 0, 0, "%g");
            ImGui::InputDouble("Courant", &options.courant, 0, 0, "%g");
            edit_boundary(options);
            edit_backend(options);
            if (options.backend == TMz::BackendType::OpenMP) {
                input_size("Threads (0: auto)", options.threads);
            }
            ImGui::InputText("Variant", &options.variant);
            edit_pulses(options);
            edit_probes(options);
            ImGui::Separator();
            if (ImGui::Button("Apply")) {
                try {
                    driver.apply();
                    message.clear();
                } catch (const std::exception &error) {
                    message = error.what();
                }
            }
            if (!(driver.edited() == driver.running())) {
                ImGui::SameLine();
                ImGui::TextDisabled("Changes not applied");
            }
        }

        // Choose the colour limit, automatic or fixed.
        void draw_view(ImguiDriver &driver)
        {
            bool automatic = driver.colour_scale() == ColourScale::Automatic;
            if (ImGui::Checkbox("Automatic colour limit", &automatic)) {
                driver.set_colour_scale(automatic ? ColourScale::Automatic : ColourScale::Fixed);
            }
            double limit = driver.colour_limit();
            if (ImGui::InputDouble("Colour limit", &limit, 0, 0, "%.4g") && limit > 0) {
                driver.set_colour_scale(ColourScale::Fixed);
                driver.set_colour_limit(limit);
            }
        }

        // Write the snapshot and probes into the output directory.
        void draw_save(ImguiDriver &driver, std::string &message)
        {
            std::string output = driver.edited().output.string();
            if (ImGui::InputText("Output", &output)) {
                driver.edited().output = output;
            }
            if (ImGui::Button("Save")) {
                try {
                    std::ostringstream log;
                    driver.save(log);
                    message = log.str();
                } catch (const std::exception &error) {
                    message = error.what();
                }
            }
        }

        // Lay out one frame: the field and the probes on the left, the controls on the right.
        void draw_frame(ImguiDriver &driver, GLuint texture, std::string &message)
        {
            const ImGuiViewport *viewport = ImGui::GetMainViewport();
            ImGui::SetNextWindowPos(viewport->WorkPos);
            ImGui::SetNextWindowSize(viewport->WorkSize);
            ImGui::Begin("fdtd_imgui", nullptr,
                         ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                             ImGuiWindowFlags_NoBringToFrontOnFocus);
            const bool hasProbes = driver.simulation().probe_count() > 0;
            const ImVec2 avail = ImGui::GetContentRegionAvail();
            ImGui::BeginChild("view", ImVec2(avail.x - PANEL_WIDTH, 0));
            const ImVec2 space = ImGui::GetContentRegionAvail();
            const float probeSpace = hasProbes ? PROBE_PLOT_HEIGHT + 8 : 0;
            draw_field(driver, texture, ImVec2(space.x, space.y - probeSpace));
            if (hasProbes) {
                draw_probes(driver);
            }
            ImGui::EndChild();
            ImGui::SameLine();
            ImGui::BeginChild("panel");
            if (ImGui::CollapsingHeader("Run", ImGuiTreeNodeFlags_DefaultOpen)) {
                draw_run(driver);
            }
            if (ImGui::CollapsingHeader("Scene", ImGuiTreeNodeFlags_DefaultOpen)) {
                draw_scene(driver, message);
            }
            if (ImGui::CollapsingHeader("View", ImGuiTreeNodeFlags_DefaultOpen)) {
                draw_view(driver);
            }
            if (ImGui::CollapsingHeader("Save")) {
                draw_save(driver, message);
            }
            if (!message.empty()) {
                ImGui::Separator();
                ImGui::TextWrapped("%s", message.c_str());
            }
            ImGui::EndChild();
            ImGui::End();
        }

        // Report a GLFW error on standard error.
        void report_glfw_error(int code, const char *description)
        {
            static_cast<void>(code);
            std::ostringstream line;
            line << "fdtd_imgui: GLFW: ";
            line << description;
            line << '\n';
            std::cerr << line.str();
        }

        // Open the window with an OpenGL 3.3 core context, or throw.
        GLFWwindow *open_window()
        {
            glfwSetErrorCallback(report_glfw_error);
            if (glfwInit() == GLFW_FALSE) {
                throw std::runtime_error("cannot initialize GLFW; is there a display?");
            }
            glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
            glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
            glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
            std::ostringstream title;
            title << "fdtd_imgui ";
            title << FDTD_VERSION_STRING;
            GLFWwindow *window = glfwCreateWindow(WINDOW_WIDTH, WINDOW_HEIGHT, title.str().c_str(),
                                                  nullptr, nullptr);
            if (window == nullptr) {
                glfwTerminate();
                throw std::runtime_error("cannot open an OpenGL 3.3 window");
            }
            glfwMakeContextCurrent(window);
            glfwSwapInterval(1);
            return window;
        }

        // Start ImGui and ImPlot on the window, in the dark theme with the zero colour behind.
        void start_imgui(GLFWwindow *window)
        {
            IMGUI_CHECKVERSION();
            ImGui::CreateContext();
            ImPlot::CreateContext();
            ImGui::GetIO().IniFilename = nullptr;
            ImGui::StyleColorsDark();
            ImGui::GetStyle().Colors[ImGuiCol_WindowBg] =
                ImVec4(float(ZERO_COLOUR.r) / 255, float(ZERO_COLOUR.g) / 255,
                       float(ZERO_COLOUR.b) / 255, 1);
            ImGui_ImplGlfw_InitForOpenGL(window, true);
            ImGui_ImplOpenGL3_Init("#version 330 core");
        }

        // Stop ImGui and ImPlot, free the texture and close the window.
        void stop_imgui(GLFWwindow *window, GLuint texture)
        {
            glDeleteTextures(1, &texture);
            ImGui_ImplOpenGL3_Shutdown();
            ImGui_ImplGlfw_Shutdown();
            ImPlot::DestroyContext();
            ImGui::DestroyContext();
            glfwDestroyWindow(window);
            glfwTerminate();
        }

        // Run frames until the window closes: advance, draw the field into the texture, lay out.
        void frame_loop(GLFWwindow *window, ImguiDriver &driver, GLuint &texture)
        {
            std::size_t nx = driver.running().nx;
            std::size_t ny = rows(driver.running());
            std::vector<Rgba> pixels(nx * ny);
            std::string message;
            while (glfwWindowShouldClose(window) == GLFW_FALSE) {
                glfwPollEvents();
                driver.advance();
                if (driver.running().nx != nx || rows(driver.running()) != ny) {
                    nx = driver.running().nx;
                    ny = rows(driver.running());
                    pixels.assign(nx * ny, ZERO_COLOUR);
                    glDeleteTextures(1, &texture);
                    texture = make_texture(nx, ny);
                }
                driver.render(pixels);
                upload(texture, nx, ny, pixels);
                ImGui_ImplOpenGL3_NewFrame();
                ImGui_ImplGlfw_NewFrame();
                ImGui::NewFrame();
                draw_frame(driver, texture, message);
                ImGui::Render();
                int width = 0;
                int height = 0;
                glfwGetFramebufferSize(window, &width, &height);
                glViewport(0, 0, width, height);
                glClearColor(0, 0, 0, 1);
                glClear(GL_COLOR_BUFFER_BIT);
                ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
                glfwSwapBuffers(window);
            }
        }
    }

    // Lerp from the zero colour to the colour of the value's sign.
    Rgba colour(double value, double limit) noexcept
    {
        if (!(limit > 0) || !std::isfinite(value)) {
            return ZERO_COLOUR;
        }
        const double t = std::min(std::fabs(value) / limit, 1.0);
        const Rgba &end = value < 0 ? NEGATIVE_COLOUR : POSITIVE_COLOUR;
        return {
            .r = blend(ZERO_COLOUR.r, end.r, t),
            .g = blend(ZERO_COLOUR.g, end.g, t),
            .b = blend(ZERO_COLOUR.b, end.b, t),
            .a = 255,
        };
    }

    // Reject CUDA, a variant the backend does not read, and a snapshot schedule.
    void check_imgui_options(const CliOptions &options)
    {
        if (options.backend == TMz::BackendType::Cuda) {
            throw std::invalid_argument("--backend: fdtd_imgui runs on serial or openmp, not cuda");
        }
        if (options.snapshot_every > 0) {
            throw std::invalid_argument("--snapshot-every: fdtd_imgui saves with its Save button");
        }
        try {
            TMz::variant_name(options.backend, options.variant);
        } catch (const std::invalid_argument &error) {
            std::ostringstream message;
            message << "--variant: ";
            message << error.what();
            throw std::invalid_argument(message.str());
        }
    }

    // Build the usage text.
    std::string imgui_usage(std::string_view program)
    {
        std::ostringstream usage;
        usage << "Usage: ";
        usage << program;
        usage << " [options]\n";
        usage << "\n";
        usage << "Interactive 2D TMz FDTD simulation. Shows Ez live as soft Gaussian Ez sources\n";
        usage << "run on a grid, with controls to play, pause and step, a panel to edit the\n";
        usage << "scene and rebuild it, and live probe traces. Runs on the serial or OpenMP\n";
        usage << "backend.\n";
        usage << "\n";
        usage << "Options, which set the first scene:\n";
        usage << "  --nx N                Cells along x (default: 200)\n";
        usage << "  --ny N                Cells along y (default: nx)\n";
        usage << "  --dx M                Cell size along x in meters (default: 1e-3)\n";
        usage << "  --dy M                Cell size along y in meters (default: dx)\n";
        usage << "  --courant S           Courant number in (0, 1] (default: 0.99)\n";
        usage << "  --steps N             Step at which playing stops (default: 300)\n";
        usage << "  --pulse I,J[,W]       Gaussian Ez source W steps wide (default W: 30);\n";
        usage << "                        repeatable; none means one at the centre\n";
        usage << "  --probe I,J           Record and plot Ez at a cell; repeatable\n";
        usage << "  --boundary B          Outer boundary, pec, pmc or pml (default: pec)\n";
        usage << "  --pml-thickness N     PML thickness in cells, 0 for none (default: 20)\n";
        usage << "  --pml-order M         Grading exponent of the PML (default: 3)\n";
        usage << "  --pml-reflection R    Target PML reflection at normal incidence, in\n";
        usage << "                        (0, 1) (default: 1e-6)\n";
        usage << "  --backend B           Backend, serial or openmp (default: serial)\n";
        usage << "  --threads N           OpenMP threads, 0 for the OpenMP default (default: 0)\n";
        usage << "  --variant V           Variant of the backend: for OpenMP, LEVEL v1 to v4\n";
        usage << "                        [+close|+spread] (default: default)\n";
        usage << "  --output DIR          Directory the Save button writes to (default: out)\n";
        usage << "  -h, --help            Show this message and exit\n";
        usage << "  -v, --version         Show the version and exit\n";
        usage << "\n";
        usage << "Example:\n";
        usage << "  ";
        usage << program;
        usage << " --nx 256 --steps 400 --boundary pml --backend openmp --pulse 96,128\n";
        usage << "      --pulse 160,128 --probe 128,200\n";
        return usage.str();
    }

    // Check the options, then build their scene.
    ImguiDriver::ImguiDriver(const CliOptions &options)
        : m_edited(options)
        , m_running(options)
        , m_sim((check_imgui_options(options), make_simulation(options)))
        , m_stop_step(options.steps)
    {
        m_sim.download();
    }

    // Settings being edited.
    CliOptions &ImguiDriver::edited() noexcept
    {
        return m_edited;
    }

    // Settings being edited.
    const CliOptions &ImguiDriver::edited() const noexcept
    {
        return m_edited;
    }

    // Settings of the scene running.
    const CliOptions &ImguiDriver::running() const noexcept
    {
        return m_running;
    }

    // Simulation of the scene running.
    const TMz::Simulation &ImguiDriver::simulation() const noexcept
    {
        return m_sim;
    }

    // Build the edited scene first, so a failure leaves the running one as it was.
    void ImguiDriver::apply()
    {
        check_imgui_options(m_edited);
        TMz::Simulation next = make_simulation(m_edited);
        m_sim = std::move(next);
        m_running = m_edited;
        m_sim.download();
        m_auto_limit = 0;
        m_rate = 0;
        m_window_cells = 0;
        m_window_time = {};
    }

    // Rebuild the running scene.
    void ImguiDriver::reset()
    {
        m_sim = make_simulation(m_running);
        m_sim.download();
        m_auto_limit = 0;
    }

    // Run up to steps_per_frame steps short of the stop step, and pause on reaching it.
    void ImguiDriver::advance()
    {
        if (m_state != RunState::Playing) {
            return;
        }
        const std::size_t step = m_sim.step_count();
        if (step < m_stop_step) {
            run_steps(std::min(m_steps_per_frame, m_stop_step - step));
        }
        if (m_sim.step_count() >= m_stop_step) {
            m_state = RunState::Paused;
        }
    }

    // Run one step.
    void ImguiDriver::step_once()
    {
        run_steps(1);
    }

    // Whether the run is playing.
    RunState ImguiDriver::state() const noexcept
    {
        return m_state;
    }

    // Play or pause.
    void ImguiDriver::set_state(RunState state) noexcept
    {
        m_state = state;
    }

    // Steps one frame runs.
    std::size_t ImguiDriver::steps_per_frame() const noexcept
    {
        return m_steps_per_frame;
    }

    // Clamp the steps per frame to 1 to MAX_STEPS_PER_FRAME.
    void ImguiDriver::set_steps_per_frame(std::size_t steps) noexcept
    {
        m_steps_per_frame = std::clamp<std::size_t>(steps, 1, MAX_STEPS_PER_FRAME);
    }

    // Step at which playing stops.
    std::size_t ImguiDriver::stop_step() const noexcept
    {
        return m_stop_step;
    }

    // Set the step at which playing stops.
    void ImguiDriver::set_stop_step(std::size_t step) noexcept
    {
        m_stop_step = step;
    }

    // How the colour limit is chosen.
    ColourScale ImguiDriver::colour_scale() const noexcept
    {
        return m_colour_scale;
    }

    // Choose how the colour limit is chosen.
    void ImguiDriver::set_colour_scale(ColourScale scale) noexcept
    {
        m_colour_scale = scale;
    }

    // The fixed limit, or the automatic one.
    double ImguiDriver::colour_limit() const noexcept
    {
        return m_colour_scale == ColourScale::Fixed ? m_fixed_limit : m_auto_limit;
    }

    // Set the fixed colour limit, ignoring a limit that is not above zero.
    void ImguiDriver::set_colour_limit(double limit) noexcept
    {
        if (limit > 0) {
            m_fixed_limit = limit;
        }
    }

    // Update the automatic limit from the frame's largest |Ez|, then colour each cell.
    void ImguiDriver::render(std::span<Rgba> pixels)
    {
        const std::size_t nx = m_sim.grid().nx();
        const std::size_t ny = m_sim.grid().ny();
        if (pixels.size() != nx * ny) {
            throw std::invalid_argument("render: the image is not nx * ny pixels");
        }
        const std::span<const FloatType> ez = m_sim.fields().ez();
        double peak = 0;
        for (const FloatType value : ez) {
            peak = std::max(peak, std::fabs(double(value)));
        }
        m_auto_limit = std::max(peak, m_auto_limit * AUTO_LIMIT_DECAY);
        const double limit = colour_limit();
        for (std::size_t j = 0; j < ny; ++j) {
            const std::size_t row = (ny - 1 - j) * nx;
            for (std::size_t i = 0; i < nx; ++i) {
                pixels[row + i] = colour(double(ez[j * nx + i]), limit);
            }
        }
    }

    // The rate of the last full window, or of the current one before there is one.
    double ImguiDriver::cells_per_second() const noexcept
    {
        if (m_rate > 0) {
            return m_rate;
        }
        const double seconds = std::chrono::duration<double>(m_window_time).count();
        return seconds > 0 ? m_window_cells / seconds : 0;
    }

    // Write the snapshot of the current step and the probes, as fdtd_cli does.
    void ImguiDriver::save(std::ostream &log) const
    {
        std::filesystem::create_directories(m_running.output);
        write_snapshot_file(m_running.output, m_sim.step_count(), m_sim.fields(), m_sim.dt(), log);
        write_probe_files(m_running, m_sim, log);
    }

    // Time the steps, download, and close the rate window once it is long enough.
    void ImguiDriver::run_steps(std::size_t nsteps)
    {
        const auto start = std::chrono::steady_clock::now();
        m_sim.run(nsteps);
        m_sim.download();
        m_window_time += std::chrono::steady_clock::now() - start;
        m_window_cells += double(nsteps) * double(m_sim.grid().nx() * m_sim.grid().ny());
        if (m_window_time >= RATE_WINDOW) {
            m_rate = m_window_cells / std::chrono::duration<double>(m_window_time).count();
            m_window_cells = 0;
            m_window_time = {};
        }
    }

    // Build the driver, open the window, and run frames until it closes.
    void run_imgui(const CliOptions &options)
    {
        ImguiDriver driver(options);
        GLFWwindow *window = open_window();
        start_imgui(window);
        GLuint texture = make_texture(driver.running().nx, rows(driver.running()));
        try {
            frame_loop(window, driver, texture);
        } catch (...) {
            stop_imgui(window, texture);
            throw;
        }
        stop_imgui(window, texture);
    }
}
