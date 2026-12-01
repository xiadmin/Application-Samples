# capture-10-images-to-file — C++ sample

Loads the XIMEA GenTL producer (`.cti`) at run time, opens the first camera through the GenTL module hierarchy, captures 10 images into application buffers and saves them as TIFF files.

| Item | Value |
|------|-------|
| Category | GenTL / low-level acquisition |
| OS platform | Cross-platform |
| Hardware platform | Cross-platform |
| API type | GenTL |
| Language | C++ |

---

## Prerequisites

| Item | Requirement |
|------|-------------|
| OS | Windows 10/11 x64 or Linux (Ubuntu 20.04+) x64 / ARM64; GenApi ships for no other platform |
| Hardware | Any XIMEA camera supported by the XIMEA GenTL producer |
| XIMEA SDK | Latest beta of the [XIMEA Software Package](https://www.ximea.com/software-downloads), including the GenTL producer and the examples (`GenTL_v1_5.h`) |
| Libraries | GenICam GenApi 3.5.1 from the EMVA GenICam Package (pinned in `dependencies/install-genapi.cmake`) and libtiff (central dependency in `dependencies/Dependencies.cmake`); each is downloaded and SHA-256 checked, or found installed; see [Third-party libraries](#third-party-libraries) |
| CMake | 3.16 or newer |
| Compiler | MSVC 2022+, GCC 9+, or Clang 10+ (C++17) |

---

## Third-party libraries

This sample uses **GenApi**, **libtiff**. Nothing is downloaded unless you ask for it; a configure that finds no installed copy stops and explains both ways.

**GenApi** is a prebuilt SDK, not built with the sample:

| `AUTOMATICALLY_DOWNLOAD_DEPENDENCIES` | What happens |
|---|---|
| not set (default) | CMake uses a copy you provide: download the GenICam Package from the [EMVA GenICam downloads](https://www.emva.org/standards-technology/genicam/genicam-downloads/) and unpack `GenApi-<version>-<platform>-SDK` and `GenApi-<version>-<platform>-Runtime` from its `Reference Implementation/<platform>/` folder into `dependencies/local/cmake/genapi/` at the repository root, or set `GenApi_DIR` to the `cmake/<platform>` folder of a copy anywhere else. Nothing is downloaded; without a copy, CMake skips the sample and explains both ways. |
| `1` | CMake runs `dependencies/install-genapi.cmake`, which downloads the GenICam Package named there into `dependencies/cache/downloads/` and unpacks GenApi into `dependencies/cache/genapi/`. The package, new or cached, is used only if its SHA-256 matches the hash pinned in that script. |

**libtiff**:

| `AUTOMATICALLY_DOWNLOAD_DEPENDENCIES` | What happens |
|---|---|
| not set (default) | CMake uses a copy you installed yourself (`sudo apt install libtiff-dev`, `brew install libtiff`, or `vcpkg install tiff`) through `find_package(TIFF)`; nothing is downloaded. A copy you build and install into `dependencies/local/cmake/<library>/` at the repository root is found with no extra options; point `CMAKE_PREFIX_PATH` at an install anywhere else outside the default locations. |
| `1` | CMake downloads the archive named in `dependencies/Dependencies.cmake` into `dependencies/cache/downloads/` and builds it with the sample. The archive, new or cached, is used only if its SHA-256 matches the hash recorded there. |

To let this and every other sample download what it needs, set `AUTOMATICALLY_DOWNLOAD_DEPENDENCIES` to `1` (`ON`, `TRUE` and `YES` work too) before you build or run; the commands below then work unchanged. Unset it to go back to your own copies.

```bash
export AUTOMATICALLY_DOWNLOAD_DEPENDENCIES=1   # Linux/macOS
```

```powershell
$env:AUTOMATICALLY_DOWNLOAD_DEPENDENCIES = '1'   # Windows PowerShell
```

---

## Build

### Linux

```bash
cd samples/gentl/cross-platform/capture-10-images-to-file
cmake -B .cmake-tmp
cmake --build .cmake-tmp
```

### Windows (PowerShell)

```powershell
cd samples\gentl\cross-platform\capture-10-images-to-file
cmake -B .cmake-tmp -A x64
cmake --build .cmake-tmp --config Release
```

The binary lands in `.cmake-tmp/build/` on Linux and `.cmake-tmp\build\` on Windows; on Windows the GenApi DLLs are copied next to it. If the GenTL headers or GenApi are not found, CMake prints a warning and skips the sample.

---

## Run

```bash
# Linux
cd samples/gentl/cross-platform/capture-10-images-to-file
.cmake-tmp/build/gentl-cross-platform-capture-10-images-to-file --output-dir images

# Windows PowerShell
cd samples\gentl\cross-platform\capture-10-images-to-file
.\.cmake-tmp\build\gentl-cross-platform-capture-10-images-to-file.exe --output-dir images
```

| Option | Default | Meaning |
|--------|---------|---------|
| `--cti <file>` | `ximea.gentl2.cti`, then `ximea.gentl.cti`, from `GENICAM_GENTL64_PATH` (`GENICAM_GENTL32_PATH` in 32-bit builds) | GenTL producer to load |
| `--output-dir <dir>` | current directory | Directory for `image_00.tiff` … `image_09.tiff`; created if missing |

---

## Expected output

The sample prints the producer and device it opens, where it read the device's GenICam XML, the image format, then the path of every saved TIFF file:

```text
Loading GenTL producer C:\XIMEA\GenTL Producer\ximea.gentl2.cti
Opening device <device id>
GenICam XML Local:<file name>;<address>;<length>?SchemaVersion=<version>
Resolution 1280x1024, pixel format Mono8, payload 1310720 bytes
Acquiring 10 images
Saved images/image_00.tiff
...
Saved images/image_09.tiff
Done
```

A producer that starts the camera together with the data stream offers no `AcquisitionStart` command; the sample then also prints `AcquisitionStart is not available; the producer starts the camera with the stream`.

Without a camera the sample prints `Error: the GenTL producer found no camera device` and exits with a failure code.

---

## Known limitations / caveats

- The sample code uses only GenTL: it talks to the producer through the GenTL C interface that it resolves from the `.cti` at run time, and the executable links no XIMEA library. The build still needs the XIMEA SDK, though: the sample's `CMakeLists.txt` calls `ximea_find_sdk(REQUIRED)`, which stops the configure when the xiAPI headers and library are not found, and `ximea_find_gentl()`, which skips the sample unless that SDK was found and `GenTL_v1_5.h` is present in the SP examples.
- Camera features are accessed by their [SFNC](https://www.emva.org/standards-technology/genicam/) names (`Width`, `Height`, `PayloadSize`, `ExposureTime`, `PixelFormat`, `AcquisitionStart`, `AcquisitionStop`, `TLParamsLocked`), never by register address. The sample asks the device port for the URL of its GenICam XML, reads the file (`Local:` from the device's register map, `File:` from disk; `http:` URLs are not supported), and loads it into a GenApi node map that is connected to the GenTL port. GenApi then turns each feature access into the `GCReadPort` / `GCWritePort` calls this camera and producer need, so the same code works with `ximea.gentl2.cti`, `ximea.gentl.cti` and any reduced ROI.
- The XIMEA producers return a `Local:` XML only to one `GCReadPort` call that reads the whole file from its start address; shorter or offset reads fail with `GC_ERR_BUFFER_TOO_SMALL` or `GC_ERR_INVALID_ADDRESS`, so the sample reads it in one call.
- The `AcquisitionStart` / `AcquisitionStop` commands and `TLParamsLocked` are used only when the device's XML offers them and they are writable.
- Only Release builds of GenApi ship; Debug builds of the sample link them too. GenApi passes only its own string and interface types across the library boundary, so the different C runtime is harmless.
- The images are saved as 8-bit monochrome TIFFs. The sample selects `Mono8` when the camera offers it and stops with an error when the camera delivers another pixel format; other pixel formats are not converted.
- A frame that does not arrive within 2 s is reported and skipped; the sample then exits with a failure code.
- Existing files with the same names in the output directory are overwritten.

---

## Links

- [GenICam GenTL standard (EMVA)](https://www.emva.org/standards-technology/genicam/)
- [GenICam Package with the GenApi reference implementation (EMVA)](https://www.emva.org/standards-technology/genicam/genicam-downloads/)
- [xiAPI documentation](https://www.ximea.com/support/wiki/apis/xiapi_manual)
- [XIMEA Software Packages](https://www.ximea.com/software-downloads)
