/*
 * C++ file for the tests of the fdtd interactive ImGui driver.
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

#include <catch2/catch_test_macros.hpp>

#include "fdtd/TMz/fdtd_tmz_output.h"
#include "fdtd/drivers/fdtd_driver_cli.h"
#include "fdtd/drivers/fdtd_driver_imgui.h"

#include <cstddef>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <vector>

using fdtd::drivers::CliOptions;
using fdtd::drivers::ColourScale;
using fdtd::drivers::ImguiDriver;
using fdtd::drivers::Rgba;
using fdtd::drivers::RunState;
using fdtd::TMz::BackendType;

namespace
{
    // Parse a list of arguments.
    CliOptions parse(std::vector<std::string_view> args)
    {
        return fdtd::drivers::parse_cli_options(args);
    }
}

// Verify the colour map: the background at zero, the end colours at the limits, clamped beyond.
TEST_CASE("ImGui colour map", "[unit][imgui]")
{
    using fdtd::drivers::colour;
    CHECK(colour(0, 1) == fdtd::drivers::ZERO_COLOUR);
    CHECK(colour(1, 1) == fdtd::drivers::POSITIVE_COLOUR);
    CHECK(colour(-1, 1) == fdtd::drivers::NEGATIVE_COLOUR);
    CHECK(colour(5, 1) == fdtd::drivers::POSITIVE_COLOUR);
    CHECK(colour(-5, 1) == fdtd::drivers::NEGATIVE_COLOUR);
    CHECK(colour(0.5, 0) == fdtd::drivers::ZERO_COLOUR);

    const Rgba half = colour(0.5, 1);
    CHECK(half.r > fdtd::drivers::ZERO_COLOUR.r);
    CHECK(half.r < fdtd::drivers::POSITIVE_COLOUR.r);
    CHECK(half.a == 255);
}

// Verify that the options are checked: CUDA, a snapshot schedule and a bad variant are refused.
TEST_CASE("ImGui driver checks its options", "[unit][imgui]")
{
    CHECK_NOTHROW(fdtd::drivers::check_imgui_options(parse({"--nx", "16"})));
    CliOptions cuda = parse({"--nx", "16"});
    cuda.backend = BackendType::Cuda;
    CHECK_THROWS_AS(fdtd::drivers::check_imgui_options(cuda), std::invalid_argument);
    CHECK_THROWS_AS(fdtd::drivers::check_imgui_options(parse({"--snapshot-every", "10"})),
                    std::invalid_argument);
    CliOptions variant = parse({"--nx", "16"});
    variant.variant = "v9";
    CHECK_THROWS_AS(fdtd::drivers::check_imgui_options(variant), std::invalid_argument);
    CHECK_THROWS_AS(ImguiDriver(cuda), std::invalid_argument);
    CHECK(fdtd::drivers::imgui_usage("fdtd_imgui").find("--snapshot-every") == std::string::npos);
}

// Verify that playing runs the steps of a frame, stops at the stop step and pauses there.
TEST_CASE("ImGui driver advances to the stop step", "[unit][imgui]")
{
    ImguiDriver driver(parse({"--nx", "24", "--steps", "10"}));
    CHECK(driver.state() == RunState::Playing);
    CHECK(driver.stop_step() == 10);
    driver.set_steps_per_frame(4);
    driver.advance();
    CHECK(driver.simulation().step_count() == 4);
    driver.advance();
    driver.advance();
    CHECK(driver.simulation().step_count() == 10);
    CHECK(driver.state() == RunState::Paused);
    driver.advance();
    CHECK(driver.simulation().step_count() == 10);
    driver.step_once();
    CHECK(driver.simulation().step_count() == 11);
    CHECK(driver.cells_per_second() > 0);

    driver.set_steps_per_frame(0);
    CHECK(driver.steps_per_frame() == 1);
    driver.set_steps_per_frame(1u << 20);
    CHECK(driver.steps_per_frame() == ImguiDriver::MAX_STEPS_PER_FRAME);

    driver.reset();
    CHECK(driver.simulation().step_count() == 0);
}

// Verify that apply rebuilds the edited scene, and keeps the running one when it fails.
TEST_CASE("ImGui driver applies the edited scene", "[unit][imgui]")
{
    ImguiDriver driver(parse({"--nx", "24", "--steps", "10"}));
    driver.step_once();
    CHECK(driver.edited() == driver.running());

    driver.edited().nx = 32;
    driver.edited().probes.push_back({.i = 4, .j = 4});
    CHECK(!(driver.edited() == driver.running()));
    driver.apply();
    CHECK(driver.edited() == driver.running());
    CHECK(driver.simulation().grid().nx() == 32);
    CHECK(driver.simulation().probe_count() == 1);
    CHECK(driver.simulation().step_count() == 0);

    driver.edited().probes.push_back({.i = 99, .j = 4});
    CHECK_THROWS_AS(driver.apply(), std::invalid_argument);
    CHECK(driver.running().probes.size() == 1);
    CHECK(driver.simulation().probe_count() == 1);

    driver.edited().probes.pop_back();
    driver.edited().backend = BackendType::Cuda;
    CHECK_THROWS_AS(driver.apply(), std::invalid_argument);
    CHECK(driver.running().backend == BackendType::Serial);
}

// Verify that render fills nx * ny pixels with cell row 0 at the bottom of the image.
TEST_CASE("ImGui driver renders Ez with j upwards", "[unit][imgui]")
{
    ImguiDriver driver(parse({"--nx", "20", "--ny", "12", "--pulse", "5,2,4", "--steps", "6"}));
    driver.set_steps_per_frame(6);
    driver.advance();
    std::vector<Rgba> pixels(20 * 12);
    driver.render(pixels);
    CHECK(driver.colour_limit() > 0);

    const auto ez = driver.simulation().fields().ez();
    const double limit = driver.colour_limit();
    CHECK(pixels[(12 - 1 - 2) * 20 + 5] == fdtd::drivers::colour(double(ez[2 * 20 + 5]), limit));
    CHECK(pixels[(12 - 1 - 2) * 20 + 5] != fdtd::drivers::ZERO_COLOUR);
    CHECK(pixels[0] == fdtd::drivers::ZERO_COLOUR);

    driver.set_colour_scale(ColourScale::Fixed);
    driver.set_colour_limit(0);
    CHECK(driver.colour_limit() == 1);
    driver.set_colour_limit(2);
    CHECK(driver.colour_limit() == 2);

    std::vector<Rgba> wrong(10);
    CHECK_THROWS_AS(driver.render(wrong), std::invalid_argument);
}

// Verify that save writes the snapshot of the current step and the probe traces.
TEST_CASE("ImGui driver saves the snapshot and probes", "[unit][imgui]")
{
    const auto dir = std::filesystem::temp_directory_path() / "fdtd_test_imgui_save";
    std::filesystem::remove_all(dir);
    CliOptions options = parse({"--nx", "16", "--probe", "8,8", "--steps", "5"});
    options.output = dir;
    ImguiDriver driver(options);
    driver.set_steps_per_frame(5);
    driver.advance();
    std::ostringstream log;
    driver.save(log);
    CHECK(std::filesystem::exists(dir / "probe_0.csv"));
    const auto snapshot = fdtd::TMz::read_snapshot(dir / "snapshot_000005.bin");
    CHECK(snapshot.step == 5);
    CHECK(log.str().find("snapshot_000005.bin") != std::string::npos);
    std::filesystem::remove_all(dir);
}
