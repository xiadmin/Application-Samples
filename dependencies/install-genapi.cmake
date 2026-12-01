# Downloads the pinned GenICam Package from emva.org, checks its SHA256 and
# unpacks the GenApi reference implementation (SDK and Runtime) for one
# platform. It only downloads and unpacks; it runs nothing it downloaded.
#
#   cmake -DInstallRoot=<dir> -DDownloadDir=<dir> -DPlatform=<platform> -P install-genapi.cmake
#
#   InstallRoot  GenApi lands in <InstallRoot>/<GenApiVersion>/<Platform>
#   DownloadDir  where the package zip is downloaded to, or already is
#   Platform     Win64_x64, Linux64_x64, Linux64_ARM or Mac64_Universal
#
# cmake/CMakeLists.txt runs this script when a sample needs GenApi, none is
# found, and AUTOMATICALLY_DOWNLOAD_DEPENDENCIES is set. It reads the pins
# below from this file, so they are the single place the GenApi version lives.
# The GenICam Package also ships the Python 'genicam' module; keep the package
# the one whose 'genicam' version dependencies/python-constraints.txt pins.

# file(ARCHIVE_EXTRACT) needs CMake 3.18.
cmake_minimum_required(VERSION 3.18)

if(NOT DEFINED GenApiPackageVersion)
    set(GenApiPackageVersion "2026.07")
endif()
if(NOT DEFINED GenApiVersion)
    set(GenApiVersion "3.5.1")
endif()
if(NOT DEFINED GenApiPackageUrl)
    set(GenApiPackageUrl "https://www.emva.org/wp-content/uploads/GenICam_Package_2026.07.zip")
endif()
# The SHA256 EMVA publishes for the package zip. The archives inside it carry no
# hash of their own; they are trusted because the zip that holds them matches.
if(NOT DEFINED GenApiPackageSha256)
    set(GenApiPackageSha256 "e74b8d982c3e7697399b03c254b6e8c596eddf0279959eba7de18734e279b64f")
endif()

foreach(_input IN ITEMS InstallRoot DownloadDir Platform)
    if(NOT DEFINED ${_input} OR "${${_input}}" STREQUAL "")
        message(FATAL_ERROR
            "install-genapi.cmake: -D${_input}=<value> is required. Usage:\n"
            "  cmake -DInstallRoot=<dir> -DDownloadDir=<dir> -DPlatform=<platform> -P install-genapi.cmake")
    endif()
endforeach()
if(NOT Platform MATCHES "^(Win64_x64|Linux64_x64|Linux64_ARM|Mac64_Universal)$")
    message(FATAL_ERROR
        "install-genapi.cmake: Platform '${Platform}' is not one of Win64_x64, "
        "Linux64_x64, Linux64_ARM or Mac64_Universal.")
endif()
string(TOLOWER "${GenApiPackageSha256}" GenApiPackageSha256)

get_filename_component(_install_root "${InstallRoot}" ABSOLUTE)
get_filename_component(_download_dir "${DownloadDir}" ABSOLUTE)
get_filename_component(_package_name "${GenApiPackageUrl}" NAME)
set(_package "${_download_dir}/${_package_name}")

if(EXISTS "${_package}")
    # Stop instead of downloading over it, so a tampered cache is reported,
    # not silently replaced.
    file(SHA256 "${_package}" _actual_sha256)
    if(NOT _actual_sha256 STREQUAL GenApiPackageSha256)
        message(FATAL_ERROR
            "install-genapi.cmake: ${_package} has SHA256 ${_actual_sha256}, but "
            "${GenApiPackageSha256} is expected. The file is damaged or was "
            "tampered with. Delete it to download it again.")
    endif()
    message(STATUS "Reusing verified ${_package}")
else()
    message(STATUS
        "Downloading ${GenApiPackageUrl} (about 135 MB, SHA256 ${GenApiPackageSha256}) "
        "into ${_download_dir}")
    file(MAKE_DIRECTORY "${_download_dir}")
    # Download under a temporary name, so an interrupted or mismatching
    # download never sits where the check above would find it.
    file(REMOVE "${_package}.part")
    file(DOWNLOAD "${GenApiPackageUrl}" "${_package}.part"
        EXPECTED_HASH SHA256=${GenApiPackageSha256}
        TLS_VERIFY ON
        INACTIVITY_TIMEOUT 60
        TIMEOUT 1800
        STATUS _status)
    list(GET _status 0 _status_code)
    if(NOT _status_code EQUAL 0)
        file(REMOVE "${_package}.part")
        message(FATAL_ERROR "install-genapi.cmake: downloading ${GenApiPackageUrl} failed: ${_status}")
    endif()
    file(RENAME "${_package}.part" "${_package}")
endif()

if(Platform STREQUAL "Win64_x64")
    set(_extension ".zip")
else()
    set(_extension ".tar.gz")
endif()
set(_inner_dir "Reference Implementation/${Platform}")
set(_inner_prefix "GenApi-${GenApiVersion}-${Platform}")
set(_stage "${_install_root}/.stage-${GenApiVersion}-${Platform}")
set(_destination "${_install_root}/${GenApiVersion}/${Platform}")

file(REMOVE_RECURSE "${_stage}" "${_destination}.partial")
message(STATUS "Unpacking GenApi ${GenApiVersion} for ${Platform} into ${_destination}")
file(ARCHIVE_EXTRACT
    INPUT "${_package}"
    DESTINATION "${_stage}"
    PATTERNS "${_inner_dir}/${_inner_prefix}-SDK${_extension}"
             "${_inner_dir}/${_inner_prefix}-Runtime${_extension}")

# SDK (headers, import libraries, CMake package) and Runtime (shared
# libraries) share one root; GenApiConfig.cmake expects both there. The
# Windows CommonRuntime archive is left out: it holds the MSVC runtime that
# every machine building with MSVC already has.
foreach(_part IN ITEMS SDK Runtime)
    set(_archive "${_stage}/${_inner_dir}/${_inner_prefix}-${_part}${_extension}")
    if(NOT EXISTS "${_archive}")
        file(REMOVE_RECURSE "${_stage}" "${_destination}.partial")
        message(FATAL_ERROR
            "install-genapi.cmake: ${_package_name} has no "
            "${_inner_dir}/${_inner_prefix}-${_part}${_extension}. Check GenApiVersion "
            "against the package contents.")
    endif()
    file(ARCHIVE_EXTRACT INPUT "${_archive}" DESTINATION "${_destination}.partial")
endforeach()
file(REMOVE_RECURSE "${_stage}")

if(NOT EXISTS "${_destination}.partial/cmake/${Platform}/GenApiConfig.cmake")
    file(REMOVE_RECURSE "${_destination}.partial")
    message(FATAL_ERROR
        "install-genapi.cmake: the GenApi SDK has no cmake/${Platform}/GenApiConfig.cmake.")
endif()

# Rename last, so an interrupted unpack never looks like an install.
file(REMOVE_RECURSE "${_destination}")
file(RENAME "${_destination}.partial" "${_destination}")
message(STATUS "GenApi ${GenApiVersion} is in ${_destination}")
