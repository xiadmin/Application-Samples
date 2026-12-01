cmake_minimum_required(VERSION 3.16)

project(gentl-cross-platform-capture-10-images-to-file VERSION 0.1.0 LANGUAGES CXX)

include("${CMAKE_CURRENT_LIST_DIR}/../../../../cmake/CMakeLists.txt")
ximea_find_sdk(REQUIRED)

ximea_find_gentl()
if(NOT XIMEA_GENTL_FOUND)
    return()
endif()
application_samples_find_genapi()
if(NOT APPLICATION_SAMPLES_GENAPI_FOUND)
    return()
endif()
application_samples_use(libtiff)

add_executable(gentl_cross_platform_capture_10_images_to_file
    main.cpp
    src/genapi_port.cpp
    src/gentl_producer.cpp
    src/tiff_writer.cpp
)
target_compile_features(gentl_cross_platform_capture_10_images_to_file PRIVATE cxx_std_17)
target_include_directories(gentl_cross_platform_capture_10_images_to_file PRIVATE include)
# The producer is loaded at run time, so the sample links no XIMEA library.
# GenApi reads the camera's GenICam XML into a node map of named features.
target_link_libraries(gentl_cross_platform_capture_10_images_to_file
    PRIVATE
        XIMEA::GenTL
        GenICam::GenApi
        TIFF::tiff
)
application_samples_genapi_runtime(TARGET gentl_cross_platform_capture_10_images_to_file)

sample_flat_output_directories(TARGET gentl_cross_platform_capture_10_images_to_file)

install(TARGETS gentl_cross_platform_capture_10_images_to_file RUNTIME DESTINATION bin)
