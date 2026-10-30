/*
 * C++ file for the command-line driver tests.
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
#include "fdtd/TMz/fdtd_tmz_simulation.h"
#include "fdtd/drivers/fdtd_driver_cli.h"

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using fdtd::drivers::CliOptions;
using fdtd::drivers::parse_cli_options;
using fdtd::TMz::BackendType;
using fdtd::TMz::Boundary;

namespace
{
    // Parse a list of arguments.
    CliOptions parse(std::vector<std::string_view> args)
    {
        return parse_cli_options(args);
    }
}

// Verify the defaults when no option is given.
TEST_CASE("Driver defaults", "[unit][driver]")
{
    const auto options = parse({});
    CHECK(options.nx == 200);
    CHECK(options.ny == 0);
    CHECK(options.steps == 300);
    CHECK(options.pulses.empty());
    CHECK(options.probes.empty());
    CHECK(options.snapshot_every == 0);
    CHECK(options.boundary == Boundary::Pec);
    const fdtd::TMz::Simulation::Options simDefaults;
    CHECK(options.pml_thickness == simDefaults.pml_thickness);
    CHECK(options.pml_order == simDefaults.pml_order);
    CHECK(options.pml_reflection == simDefaults.pml_reflection);
    CHECK(options.backend == BackendType::Serial);
    CHECK(options.threads == 0);
    CHECK(options.variant == "default");
    CHECK(options.output == "out");
    CHECK_FALSE(options.help);
}

// Verify every option, with the value after '=' or as the next argument.
TEST_CASE("Driver parses every option", "[unit][driver]")
{
    const auto options = parse({"--nx",        "64",
                                "--ny=32",     "--dx",
                                "2e-3",        "--dy=1e-3",
                                "--courant",   "0.5",
                                "--steps=40",  "--pulse",
                                "10,12",       "--pulse=20,22,8",
                                "--probe",     "5,6",
                                "--probe=7,8", "--snapshot-every",
                                "10",          "--boundary=pmc",
                                "--backend",   "serial",
                                "--output",    "dir",
                                "--help",      "-v"});
    CHECK(options.nx == 64);
    CHECK(options.ny == 32);
    CHECK(options.dx == 2e-3);
    CHECK(options.dy == 1e-3);
    CHECK(options.courant == 0.5);
    CHECK(options.steps == 40);
    REQUIRE(options.pulses.size() == 2);
    CHECK(options.pulses[0].i == 10);
    CHECK(options.pulses[0].j == 12);
    CHECK(options.pulses[0].width == 30);
    CHECK(options.pulses[1].width == 8);
    REQUIRE(options.probes.size() == 2);
    CHECK(options.probes[1].i == 7);
    CHECK(options.probes[1].j == 8);
    CHECK(options.snapshot_every == 10);
    CHECK(options.boundary == Boundary::Pmc);
    CHECK(options.output == "dir");
    CHECK(options.help);
    CHECK(options.version);
}

// Verify the PML boundary and its settings.
TEST_CASE("Driver parses the PML options", "[unit][driver]")
{
    const auto options = parse(
        {"--boundary", "pml", "--pml-thickness", "8", "--pml-order=2", "--pml-reflection", "1e-4"});
    CHECK(options.boundary == Boundary::Pml);
    CHECK(options.pml_thickness == 8);
    CHECK(options.pml_order == 2);
    CHECK(options.pml_reflection == 1e-4);
    CHECK(parse({"--pml-thickness=0"}).pml_thickness == 0);
}

// Verify the OpenMP thread count and variant.
TEST_CASE("Driver parses the OpenMP options", "[unit][driver]")
{
    const auto options = parse({"--backend", "openmp", "--threads", "3", "--variant=v2"});
    CHECK(options.backend == BackendType::OpenMP);
    CHECK(options.threads == 3);
    CHECK(options.variant == "v2");
}

// Verify a CUDA variant, given before or after the backend.
TEST_CASE("Driver parses a CUDA variant", "[unit][driver]")
{
    CHECK(parse({"--backend", "cuda", "--variant", "v4:16x16"}).variant == "v4:16x16");
    const auto options = parse({"--variant=v1+async", "--backend=cuda"});
    CHECK(options.backend == BackendType::Cuda);
    CHECK(options.variant == "v1+async");
}

// Verify that bad arguments throw.
TEST_CASE("Driver rejects bad arguments", "[unit][driver]")
{
    CHECK_THROWS_AS(parse({"--nx"}), std::invalid_argument);
    CHECK_THROWS_AS(parse({"--nx", "ten"}), std::invalid_argument);
    CHECK_THROWS_AS(parse({"--nx=-3"}), std::invalid_argument);
    CHECK_THROWS_AS(parse({"--dx", "0"}), std::invalid_argument);
    CHECK_THROWS_AS(parse({"--courant=nan"}), std::invalid_argument);
    CHECK_THROWS_AS(parse({"--pulse", "1"}), std::invalid_argument);
    CHECK_THROWS_AS(parse({"--pulse", "1,2,3,4"}), std::invalid_argument);
    CHECK_THROWS_AS(parse({"--probe", "1,2,3"}), std::invalid_argument);
    CHECK_THROWS_AS(parse({"--boundary", "abc"}), std::invalid_argument);
    CHECK_THROWS_AS(parse({"--boundary", "PML"}), std::invalid_argument);
    CHECK_THROWS_AS(parse({"--pml-thickness", "-1"}), std::invalid_argument);
    CHECK_THROWS_AS(parse({"--pml-order", "0"}), std::invalid_argument);
    CHECK_THROWS_AS(parse({"--pml-reflection=nan"}), std::invalid_argument);
    CHECK_THROWS_AS(parse({"--backend", "gpu"}), std::invalid_argument);
    CHECK_THROWS_AS(parse({"--threads", "two"}), std::invalid_argument);
    CHECK_THROWS_AS(parse({"--variant", "fast"}), std::invalid_argument);
    CHECK_THROWS_AS(parse({"--variant", "v2:4x4"}), std::invalid_argument);
    CHECK_THROWS_AS(parse({"--variant", "v1"}), std::invalid_argument);
    CHECK_THROWS_AS(parse({"--variant", "v1:32x8", "--backend", "openmp"}), std::invalid_argument);
    CHECK_THROWS_AS(parse({"--backend", "cuda", "--variant", "tiles"}), std::invalid_argument);
    CHECK_THROWS_AS(parse({"--output="}), std::invalid_argument);
    CHECK_THROWS_AS(parse({"--frobnicate", "1"}), std::invalid_argument);
    CHECK_THROWS_AS(parse({"stray"}), std::invalid_argument);
}

// Verify that the simulation of the options has their grid, time step, sources and probes, with
// a centre pulse when none is given, a square grid when ny is not, and a bad probe rejected.
TEST_CASE("Driver makes the simulation of the options", "[unit][driver]")
{
    const auto options = parse({"--nx", "40", "--ny", "30", "--dx", "2e-3", "--courant", "0.5",
                                "--pulse", "10,10", "--pulse", "20,15,12", "--probe", "5,5",
                                "--boundary", "pml", "--pml-thickness", "6"});
    const fdtd::TMz::Simulation sim = fdtd::drivers::make_simulation(options);
    CHECK(sim.grid().nx() == 40);
    CHECK(sim.grid().ny() == 30);
    CHECK(sim.options().boundary == Boundary::Pml);
    CHECK(sim.options().pml_thickness == 6);
    CHECK(sim.options().courant == 0.5);
    CHECK(sim.dt() == fdtd::TMz::courant_dt(sim.grid(), 0.5));
    CHECK(sim.source_count() == 2);
    CHECK(sim.probe_count() == 1);
    CHECK(sim.step_count() == 0);

    const fdtd::TMz::Simulation centred = fdtd::drivers::make_simulation(parse({"--nx", "16"}));
    CHECK(centred.grid().ny() == 16);
    CHECK(centred.source_count() == 1);
    CHECK(centred.probe_count() == 0);

    CHECK_THROWS_AS(fdtd::drivers::make_simulation(parse({"--nx", "8", "--probe", "9,1"})),
                    std::invalid_argument);
}

// Verify that a small run writes its files and that the last snapshot agrees with the probe.
TEST_CASE("Driver smoke run", "[unit][driver]")
{
    const auto dir = std::filesystem::temp_directory_path() / "fdtd_test_driver_smoke";
    std::filesystem::remove_all(dir);
    auto options = parse({"--nx", "32", "--ny", "24", "--steps", "25", "--probe", "20,12",
                          "--snapshot-every", "10", "--boundary", "pmc"});
    options.output = dir;
    std::ostringstream log;
    fdtd::drivers::run_cli(options, log);

    for (const char *name : {"snapshot_000000.bin", "snapshot_000010.bin", "snapshot_000020.bin",
                             "snapshot_000025.bin", "probe_0.csv"}) {
        CAPTURE(name);
        CHECK(std::filesystem::exists(dir / name));
    }
    const auto last = fdtd::TMz::read_snapshot(dir / "snapshot_000025.bin");
    CHECK(last.nx == 32);
    CHECK(last.ny == 24);
    CHECK(last.step == 25);

    std::ifstream csv(dir / "probe_0.csv");
    std::string line;
    std::string previous;
    while (std::getline(csv, line)) {
        previous = line;
    }
    const std::string value = previous.substr(previous.rfind(',') + 1);
    CHECK(std::stod(value) == last.ez[12 * 32 + 20]);
    CHECK(std::stod(value) != 0);
    CHECK(log.str().find("probe_0.csv") != std::string::npos);
    std::filesystem::remove_all(dir);
}

// Verify that a PML run writes its files, keeps the wall at zero and logs the boundary.
TEST_CASE("Driver smoke run with the PML", "[unit][driver]")
{
    const auto dir = std::filesystem::temp_directory_path() / "fdtd_test_driver_pml";
    std::filesystem::remove_all(dir);
    auto options = parse({"--nx", "48", "--ny", "40", "--steps", "60", "--probe", "30,20",
                          "--snapshot-every", "30", "--boundary", "pml", "--pml-thickness", "8"});
    options.output = dir;
    std::ostringstream log;
    fdtd::drivers::run_cli(options, log);

    CHECK(std::filesystem::exists(dir / "probe_0.csv"));
    const auto last = fdtd::TMz::read_snapshot(dir / "snapshot_000060.bin");
    REQUIRE(last.nx == 48);
    REQUIRE(last.ny == 40);
    bool edgeZero = true;
    for (std::size_t i = 0; i < last.nx; ++i) {
        edgeZero = edgeZero && last.ez[i] == 0 && last.ez[(last.ny - 1) * last.nx + i] == 0;
    }
    for (std::size_t j = 0; j < last.ny; ++j) {
        edgeZero = edgeZero && last.ez[j * last.nx] == 0 && last.ez[j * last.nx + last.nx - 1] == 0;
    }
    CHECK(edgeZero);
    CHECK(last.ez[20 * 48 + 24] != 0);
    CHECK(log.str().find("boundary pml (8 cells)") != std::string::npos);
    std::filesystem::remove_all(dir);
}

// Verify that an OpenMP run logs its variant and writes the same probe as a serial run.
TEST_CASE("Driver smoke run on OpenMP", "[unit][driver][openmp]")
{
    if (!fdtd::TMz::is_backend_available(BackendType::OpenMP)) {
        SKIP("the OpenMP backend is not compiled in");
    }
    const auto dir = std::filesystem::temp_directory_path() / "fdtd_test_driver_openmp";
    std::filesystem::remove_all(dir);
    auto options = parse({"--nx", "32", "--steps", "20", "--probe", "20,16"});
    options.output = dir / "serial";
    std::ostringstream log;
    fdtd::drivers::run_cli(options, log);
    options = parse({"--nx", "32", "--steps", "20", "--probe", "20,16", "--backend", "openmp",
                     "--threads", "2", "--variant", "v1"});
    options.output = dir / "openmp";
    fdtd::drivers::run_cli(options, log);

    CHECK(log.str().find("on openmp (v1, 2 threads)") != std::string::npos);
    std::ifstream serial(dir / "serial" / "probe_0.csv");
    std::ifstream openmp(dir / "openmp" / "probe_0.csv");
    std::ostringstream a;
    std::ostringstream b;
    a << serial.rdbuf();
    b << openmp.rdbuf();
    CHECK(a.str() == b.str());
    std::filesystem::remove_all(dir);
}

// Verify that a CUDA run logs its variant and writes a probe trace as long as serial's.
TEST_CASE("Driver smoke run on CUDA", "[unit][driver][cuda]")
{
    if (!fdtd::TMz::is_backend_available(BackendType::Cuda)) {
        SKIP("the CUDA backend is not compiled in, or no device is present");
    }
    const auto dir = std::filesystem::temp_directory_path() / "fdtd_test_driver_cuda";
    std::filesystem::remove_all(dir);
    auto options = parse({"--nx", "32", "--steps", "20", "--probe", "20,16"});
    options.output = dir / "serial";
    std::ostringstream log;
    fdtd::drivers::run_cli(options, log);
    options = parse({"--nx", "32", "--steps", "20", "--probe", "20,16", "--backend", "cuda",
                     "--variant", "v4:16x16"});
    options.output = dir / "cuda";
    fdtd::drivers::run_cli(options, log);

    CHECK(log.str().find("on cuda (v4:16x16)") != std::string::npos);
    std::ifstream serial(dir / "serial" / "probe_0.csv");
    std::ifstream cuda(dir / "cuda" / "probe_0.csv");
    std::string line;
    std::size_t serialLines = 0;
    while (std::getline(serial, line)) {
        ++serialLines;
    }
    std::size_t cudaLines = 0;
    while (std::getline(cuda, line)) {
        ++cudaLines;
    }
    CHECK(serialLines > 20);
    CHECK(cudaLines == serialLines);
    std::filesystem::remove_all(dir);
}

// Verify that the run rejects PML settings the simulation refuses.
TEST_CASE("Driver rejects bad PML settings", "[unit][driver]")
{
    const auto dir = std::filesystem::temp_directory_path() / "fdtd_test_driver_pml_bad";
    std::ostringstream log;
    auto reflection = parse({"--nx", "32", "--steps", "1", "--boundary", "pml", "--pml-thickness",
                             "4", "--pml-reflection", "2"});
    reflection.output = dir;
    CHECK_THROWS_AS(fdtd::drivers::run_cli(reflection, log), std::invalid_argument);
    auto inside = parse({"--nx", "32", "--steps", "1", "--boundary", "pml", "--pml-thickness", "4",
                         "--pulse", "2,16"});
    inside.output = dir;
    CHECK_THROWS_AS(fdtd::drivers::run_cli(inside, log), std::invalid_argument);
    auto thick =
        parse({"--nx", "32", "--steps", "1", "--boundary", "pml", "--pml-thickness", "16"});
    thick.output = dir;
    CHECK_THROWS_AS(fdtd::drivers::run_cli(thick, log), std::invalid_argument);
    std::filesystem::remove_all(dir);
}
