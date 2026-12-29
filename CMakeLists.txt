cmake_minimum_required(VERSION 3.24)

project(SemanticSegmentation-Libtorch
    VERSION 2.0.0
    DESCRIPTION "LibTorch example of semantic segmentation (DeepLabV3 / FCN on MS COCO)"
    LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# LibTorch: pass -DCMAKE_PREFIX_PATH=/path/to/libtorch (or use the Docker image).
find_package(Torch REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs highgui)

# JSON parser for the COCO annotation files. Uses the system package when
# available and downloads the header-only library otherwise.
find_package(nlohmann_json 3.11 QUIET)
if(NOT nlohmann_json_FOUND)
    include(FetchContent)
    FetchContent_Declare(nlohmann_json
        URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
        URL_HASH SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa)
    FetchContent_MakeAvailable(nlohmann_json)
endif()

add_library(segmentation STATIC
    src/cocoapi/coco_note.cpp
    src/cocoapi/mask.cpp
    src/cocoapi/mask_api.cpp
    src/dataset/coco_dataset.cpp
    src/models/intermediate_layer_getter.cpp
    src/models/resnet.cpp
    src/models/segmentation/deeplabv3.cpp
    src/models/segmentation/segmentation_model.cpp
    src/utils/metric_logger.cpp
    src/utils/state_dict.cpp
    src/utils/transforms.cpp)

target_include_directories(segmentation PUBLIC include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(segmentation
    PUBLIC ${TORCH_LIBRARIES} ${OpenCV_LIBS}
    PRIVATE nlohmann_json::nlohmann_json)

add_executable(${PROJECT_NAME} src/main.cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE segmentation)

if(MSVC)
    target_compile_options(segmentation PRIVATE /W3 /utf-8)
    # Copy the LibTorch DLLs next to the executable.
    file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")
    add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${TORCH_DLLS} $<TARGET_FILE_DIR:${PROJECT_NAME}>)
else()
    target_compile_options(segmentation PRIVATE -Wall -Wextra)
    # Vendored from cocoapi, kept as close to upstream as possible.
    set_source_files_properties(src/cocoapi/mask_api.cpp PROPERTIES COMPILE_OPTIONS -w)
endif()

install(TARGETS ${PROJECT_NAME} RUNTIME DESTINATION bin)

# End-to-end smoke test on a tiny generated COCO dataset (CPU, random weights).
include(CTest)
if(BUILD_TESTING)
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_FOUND)
        add_test(NAME smoke
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/smoke_test.py
                    $<TARGET_FILE:${PROJECT_NAME}> ${CMAKE_CURRENT_BINARY_DIR}/smoke)
        set_tests_properties(smoke PROPERTIES TIMEOUT 900)
    endif()
endif()
