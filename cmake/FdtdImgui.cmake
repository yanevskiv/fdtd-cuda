# Detection of the optional fdtd_imgui program. GLFW and OpenGL come from the system, and the
# program is built when both are found. Dear ImGui and ImPlot are fetched at pinned releases.

find_package(glfw3 3.3 QUIET)
find_package(OpenGL QUIET)
if(glfw3_FOUND AND OPENGL_FOUND)
    set(fdtd_imgui_found ON)
else()
    set(fdtd_imgui_found OFF)
endif()
if(NOT PROJECT_IS_TOP_LEVEL)
    set(fdtd_imgui_found OFF)
endif()
option(FDTD_BUILD_IMGUI "Build the fdtd_imgui program (needs GLFW and OpenGL)" ${fdtd_imgui_found})
if(FDTD_BUILD_IMGUI AND NOT (glfw3_FOUND AND OPENGL_FOUND))
    message(FATAL_ERROR "FDTD_BUILD_IMGUI is ON but GLFW 3.3 or later and OpenGL were not both found")
endif()

if(FDTD_BUILD_IMGUI)
    include(FetchContent)
    FetchContent_Declare(imgui
        GIT_REPOSITORY https://github.com/ocornut/imgui.git
        GIT_TAG v1.93.0
        GIT_SHALLOW TRUE)
    FetchContent_Declare(implot
        GIT_REPOSITORY https://github.com/epezent/implot.git
        GIT_TAG v1.1
        GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(imgui implot)

    # Neither project has CMake, so their sources make one static library, built without the
    # project's warnings, with system include directories so FDTD_WERROR covers our code only.
    add_library(fdtd_imgui_deps STATIC
        ${imgui_SOURCE_DIR}/imgui.cpp
        ${imgui_SOURCE_DIR}/imgui_draw.cpp
        ${imgui_SOURCE_DIR}/imgui_tables.cpp
        ${imgui_SOURCE_DIR}/imgui_widgets.cpp
        ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
        ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp
        ${imgui_SOURCE_DIR}/misc/cpp/imgui_stdlib.cpp
        ${implot_SOURCE_DIR}/implot.cpp
        ${implot_SOURCE_DIR}/implot_items.cpp)
    target_include_directories(fdtd_imgui_deps SYSTEM PUBLIC
        ${imgui_SOURCE_DIR}
        ${imgui_SOURCE_DIR}/backends
        ${imgui_SOURCE_DIR}/misc/cpp
        ${implot_SOURCE_DIR})
    target_link_libraries(fdtd_imgui_deps PUBLIC glfw OpenGL::GL)
endif()
