/*
 * C++ header for the fdtd interactive ImGui driver.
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

#ifndef FDTD_DRIVER_IMGUI_H
#define FDTD_DRIVER_IMGUI_H

#include "fdtd/TMz/fdtd_tmz_simulation.h"
#include "fdtd/drivers/fdtd_driver_cli.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <ostream>
#include <span>
#include <string>
#include <string_view>

/** Namespace for the fdtd library. */
namespace fdtd
{
    /** Namespace for the programs that drive a simulation. */
    namespace drivers
    {
        /** A pixel of the field image: red, green, blue and alpha bytes, as GL_RGBA reads them. */
        struct Rgba
        {
            /** Red. */
            std::uint8_t r;

            /** Green. */
            std::uint8_t g;

            /** Blue. */
            std::uint8_t b;

            /** Alpha, 255 for opaque. */
            std::uint8_t a;

            /** Pixels are equal when every byte is. */
            bool operator==(const Rgba &) const = default;
        };

        /**
         * Colour of a zero field, and the window background, which the program sets from it: the
         * grey of ImGui's dark theme, so a quiet field blends into the window.
         */
        inline constexpr Rgba ZERO_COLOUR = {.r = 46, .g = 46, .b = 46, .a = 255};

        /** Colour of a field at the positive limit: a warm amber. */
        inline constexpr Rgba POSITIVE_COLOUR = {.r = 255, .g = 176, .b = 32, .a = 255};

        /** Colour of a field at the negative limit: a cool cyan. */
        inline constexpr Rgba NEGATIVE_COLOUR = {.r = 32, .g = 200, .b = 255, .a = 255};

        /** Whether the run advances on each frame. */
        enum class RunState {
            /** The run waits; step_once() still steps. */
            Paused,

            /** Each frame runs steps_per_frame() steps, up to stop_step(). */
            Playing
        };

        /** How the colour limit is chosen. */
        enum class ColourScale {
            /** The largest |Ez| of the frame, decaying slowly when the field falls. */
            Automatic,

            /** The limit set with set_colour_limit(). */
            Fixed
        };

        /**
         * Colour of a field value.
         *
         * ZERO_COLOUR at 0, blending linearly to POSITIVE_COLOUR at +limit and NEGATIVE_COLOUR at
         * -limit, and clamped beyond. A limit of zero or less gives ZERO_COLOUR.
         *
         * @param value Field value.
         * @param limit Value given the full colour.
         * @return The pixel.
         */
        Rgba colour(double value, double limit) noexcept;

        /**
         * Check that options suit fdtd_imgui: a host backend, a variant the backend reads, and
         * no snapshot schedule, since the window replaces the snapshots.
         *
         * @param options Settings of the run.
         * @throws std::invalid_argument Naming the option at fault.
         */
        void check_imgui_options(const CliOptions &options);

        /**
         * Usage text of the fdtd_imgui program.
         *
         * @param program Name to show for the program.
         * @return The text, ending in a newline.
         */
        std::string imgui_usage(std::string_view program);

        /**
         * The state of the interactive program, with no window in it: the scene being edited,
         * the scene running and its simulation, the run controls, and the field image.
         */
        class ImguiDriver
        {
        public:
            /** Most steps one frame runs. */
            static constexpr std::size_t MAX_STEPS_PER_FRAME = 1000;

            /** Steps one frame runs at the start. */
            static constexpr std::size_t DEFAULT_STEPS_PER_FRAME = 4;

            /** Factor by which the automatic colour limit falls each frame, at most. */
            static constexpr double AUTO_LIMIT_DECAY = 0.98;

            /**
             * Build the scene of the options and start playing it.
             *
             * @param options Settings of the run; its steps are the stop step.
             * @throws std::invalid_argument On options check_imgui_options() or the simulation
             *         rejects.
             */
            explicit ImguiDriver(const CliOptions &options);

            /**
             * Settings being edited, which apply() makes the running scene.
             *
             * @return The settings.
             */
            CliOptions &edited() noexcept;

            /**
             * Settings being edited.
             *
             * @return The settings.
             */
            const CliOptions &edited() const noexcept;

            /**
             * Settings of the scene running.
             *
             * @return The settings.
             */
            const CliOptions &running() const noexcept;

            /**
             * Simulation of the scene running, its fields downloaded after each advance.
             *
             * @return The simulation.
             */
            const TMz::Simulation &simulation() const noexcept;

            /**
             * Make the edited settings the running scene, at step zero. On an error the running
             * scene is kept.
             *
             * @throws std::invalid_argument On settings check_imgui_options() or the simulation
             *         rejects.
             */
            void apply();

            /** Restart the running scene at step zero. */
            void reset();

            /** Run the steps of one frame when playing, never past the stop step, and pause there.
             */
            void advance();

            /** Run one step, playing or not. */
            void step_once();

            /**
             * Whether the run is playing.
             *
             * @return The state.
             */
            RunState state() const noexcept;

            /**
             * Play or pause.
             *
             * @param state The new state.
             */
            void set_state(RunState state) noexcept;

            /**
             * Steps one frame runs.
             *
             * @return The count, 1 to MAX_STEPS_PER_FRAME.
             */
            std::size_t steps_per_frame() const noexcept;

            /**
             * Set the steps one frame runs.
             *
             * @param steps The count, clamped to 1 to MAX_STEPS_PER_FRAME.
             */
            void set_steps_per_frame(std::size_t steps) noexcept;

            /**
             * Step at which playing stops.
             *
             * @return The step.
             */
            std::size_t stop_step() const noexcept;

            /**
             * Set the step at which playing stops.
             *
             * @param step The step.
             */
            void set_stop_step(std::size_t step) noexcept;

            /**
             * How the colour limit is chosen.
             *
             * @return The scale.
             */
            ColourScale colour_scale() const noexcept;

            /**
             * Choose how the colour limit is chosen.
             *
             * @param scale The scale.
             */
            void set_colour_scale(ColourScale scale) noexcept;

            /**
             * Limit the image is drawn with: the fixed one, or the automatic one of the last
             * render().
             *
             * @return The limit.
             */
            double colour_limit() const noexcept;

            /**
             * Set the fixed colour limit.
             *
             * @param limit The limit, above zero.
             */
            void set_colour_limit(double limit) noexcept;

            /**
             * Draw Ez into an image of nx by ny pixels, rows top to bottom, so that cell row j
             * is image row ny - 1 - j and j grows upwards. Updates the automatic limit first.
             *
             * @param pixels The image.
             * @throws std::invalid_argument When the image is not nx * ny pixels.
             */
            void render(std::span<Rgba> pixels);

            /**
             * Cells updated per second of stepping, over the last half second of it.
             *
             * @return The rate, zero before any step.
             */
            double cells_per_second() const noexcept;

            /**
             * Write the current Ez snapshot and the probe traces so far into the output
             * directory of the running scene, as fdtd_cli writes them.
             *
             * @param log Stream for the lines naming the files.
             * @throws std::runtime_error When a file cannot be written.
             */
            void save(std::ostream &log) const;

        private:
            /**
             * Run steps, download the fields and update the rate.
             *
             * @param nsteps Number of steps.
             */
            void run_steps(std::size_t nsteps);

            /** Settings being edited. */
            CliOptions m_edited;

            /** Settings of the scene running. */
            CliOptions m_running;

            /** Simulation of the scene running. */
            TMz::Simulation m_sim;

            /** Whether frames advance. */
            RunState m_state = RunState::Playing;

            /** Steps per frame. */
            std::size_t m_steps_per_frame = DEFAULT_STEPS_PER_FRAME;

            /** Step at which playing stops. */
            std::size_t m_stop_step = 0;

            /** How the colour limit is chosen. */
            ColourScale m_colour_scale = ColourScale::Automatic;

            /** Fixed colour limit. */
            double m_fixed_limit = 1;

            /** Automatic colour limit of the last render. */
            double m_auto_limit = 0;

            /** Cells per second of the last full window. */
            double m_rate = 0;

            /** Cells updated in the current window. */
            double m_window_cells = 0;

            /** Time spent stepping in the current window. */
            std::chrono::steady_clock::duration m_window_time{};
        };

        /**
         * Open the window and run the scene of the options until it is closed.
         *
         * @param options Settings of the run.
         * @throws std::invalid_argument On options the driver rejects.
         * @throws std::runtime_error When the window cannot be opened.
         */
        void run_imgui(const CliOptions &options);
    }
}

#endif
