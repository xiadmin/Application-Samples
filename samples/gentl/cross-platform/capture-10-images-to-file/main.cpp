/*
 * Sample name: capture-10-images-to-file
 * Category: GenTL / low-level acquisition
 * OS platform: Cross-platform
 * Hardware platform: Cross-platform
 * API type: GenTL
 * Short description: Loads the XIMEA GenTL producer (`.cti`) at run time,
 * opens the first camera through the GenTL module hierarchy, captures 10
 * images into application buffers and saves them as TIFF files.
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <GenApi/GenApi.h>

#include <GenTL_v1_5.h>

#include "genapi_port.h"
#include "gentl_producer.h"
#include "tiff_writer.h"

namespace fs = std::filesystem;

static constexpr int frameCount = 10;
static constexpr int bufferCount = 10;
static constexpr std::size_t bufferAlignment = 4096;
static constexpr std::uint64_t frameTimeoutMs = 2000;
static constexpr std::uint64_t discoveryTimeoutMs = 5000;
static constexpr float exposureUs = 1000.0f;

struct Options
{
    std::string ctiPath;
    fs::path outputDir = ".";
};

static void printUsage(const char* p_program)
{
    std::cout << "Usage: " << p_program << " [--cti <producer.cti>] [--output-dir <dir>]\n"
              << "  --cti         GenTL producer to load. Default: ximea.gentl2.cti or\n"
              << "                ximea.gentl.cti from GENICAM_GENTL64_PATH (GENICAM_GENTL32_PATH\n"
              << "                in 32-bit builds).\n"
              << "  --output-dir  Directory for the TIFF files. Default: current directory.\n";
}

static std::optional<Options> parseArguments(int argc, char* argv[], bool& isHelpRequested)
{
    Options options;
    for (int i = 1; i < argc; ++i)
    {
        const std::string argument = argv[i];
        const bool hasValue = i + 1 < argc;
        if (argument == "--help" || argument == "-h")
        {
            isHelpRequested = true;
            return std::nullopt;
        }
        if (argument == "--cti" && hasValue)
            options.ctiPath = argv[++i];
        else if (argument == "--output-dir" && hasValue)
            options.outputDir = argv[++i];
        else
        {
            std::cerr << "Error: unknown or incomplete argument '" << argument << "'\n";
            return std::nullopt;
        }
    }
    return options;
}

// Looks for a XIMEA producer in the directories listed by the standard GenTL
// environment variable. The current producer is preferred over the legacy one.
static std::string findXimeaProducer()
{
    const char* p_variable = sizeof(void*) == 8 ? "GENICAM_GENTL64_PATH" : "GENICAM_GENTL32_PATH";
    const char* p_searchPath = std::getenv(p_variable);
    if (p_searchPath == nullptr)
        return {};

#ifdef _WIN32
    const char separator = ';';
#else
    const char separator = ':';
#endif

    for (const char* p_fileName : {"ximea.gentl2.cti", "ximea.gentl.cti"})
    {
        std::stringstream directories(p_searchPath);
        std::string directory;
        while (std::getline(directories, directory, separator))
        {
            if (directory.empty())
                continue;
            const fs::path candidate = fs::path(directory) / p_fileName;
            std::error_code error;
            if (fs::is_regular_file(candidate, error))
                return candidate.string();
        }
    }
    return {};
}

// Returns the named feature, or throws when the device's GenICam XML has no
// such feature of type T (CIntegerPtr, CFloatPtr, ...).
template <typename T>
static T requireFeature(GenApi::CNodeMapRef& nodeMap, const char* p_name)
{
    T feature = nodeMap._GetNode(p_name);
    if (!feature.IsValid())
        throw std::runtime_error(std::string("the camera device has no ") + p_name + " feature of the expected type");
    return feature;
}

// The sample saves 8-bit monochrome TIFFs, so it asks for Mono8 where the
// camera offers it.
static void selectMono8(GenApi::CNodeMapRef& nodeMap)
{
    GenApi::CEnumerationPtr pixelFormat = nodeMap._GetNode("PixelFormat");
    if (!GenApi::IsWritable(pixelFormat))
        return;
    GenApi::CEnumEntryPtr mono8 = pixelFormat->GetEntryByName("Mono8");
    if (GenApi::IsAvailable(mono8))
        pixelFormat->SetIntValue(mono8->GetValue());
}

// Executes a command feature if the device offers it now. Returns false when
// it does not; for AcquisitionStart and AcquisitionStop this means the
// producer starts and stops the camera itself with the data stream.
static bool executeIfAvailable(GenApi::CNodeMapRef& nodeMap, const char* p_name)
{
    GenApi::CCommandPtr command = nodeMap._GetNode(p_name);
    if (!GenApi::IsAvailable(command) || !GenApi::IsWritable(command))
        return false;
    command->Execute();
    return true;
}

// Sets an integer feature if the device offers it now. Returns false when it
// does not.
static bool setIntegerIfWritable(GenApi::CNodeMapRef& nodeMap, const char* p_name, std::int64_t value)
{
    GenApi::CIntegerPtr feature = nodeMap._GetNode(p_name);
    if (!GenApi::IsWritable(feature))
        return false;
    feature->SetValue(value);
    return true;
}

static int run(const Options& options)
{
    const std::string ctiPath = options.ctiPath.empty() ? findXimeaProducer() : options.ctiPath;
    if (ctiPath.empty())
    {
        std::cerr << "Error: no XIMEA GenTL producer found, so no camera device can be opened. "
                     "Set GENICAM_GENTL64_PATH or pass --cti <producer.cti>.\n";
        return EXIT_FAILURE;
    }

    std::cout << "Loading GenTL producer " << ctiPath << "\n";
    sample::GenTLProducer producer(ctiPath);
    const sample::GenTLApi& api = producer.api();

    GenTL::TL_HANDLE system = nullptr;
    sample::checkGc(api.tlOpen(&system), "TLOpen");
    sample::ScopeGuard closeSystem([&] { sample::reportCleanupFailure(api.tlClose(system), "TLClose"); });
    sample::checkGc(api.tlUpdateInterfaceList(system, nullptr, discoveryTimeoutMs), "TLUpdateInterfaceList");

    // Open the first interface that reports at least one device.
    std::uint32_t interfaceCount = 0;
    sample::checkGc(api.tlGetNumInterfaces(system, &interfaceCount), "TLGetNumInterfaces");
    GenTL::IF_HANDLE interfaceHandle = nullptr;
    for (std::uint32_t i = 0; i < interfaceCount && interfaceHandle == nullptr; ++i)
    {
        char interfaceId[256] = "";
        std::size_t size = sizeof(interfaceId);
        sample::checkGc(api.tlGetInterfaceID(system, i, interfaceId, &size), "TLGetInterfaceID");

        GenTL::IF_HANDLE candidate = nullptr;
        sample::checkGc(api.tlOpenInterface(system, interfaceId, &candidate), "TLOpenInterface");
        std::uint32_t deviceCount = 0;
        const GenTL::GC_ERROR updateStatus = api.ifUpdateDeviceList(candidate, nullptr, discoveryTimeoutMs);
        const GenTL::GC_ERROR countStatus = api.ifGetNumDevices(candidate, &deviceCount);
        if (updateStatus == GenTL::GC_ERR_SUCCESS && countStatus == GenTL::GC_ERR_SUCCESS && deviceCount > 0)
            interfaceHandle = candidate;
        else
            sample::reportCleanupFailure(api.ifClose(candidate), "IFClose");
    }
    if (interfaceHandle == nullptr)
    {
        std::cerr << "Error: the GenTL producer found no camera device\n";
        return EXIT_FAILURE;
    }
    sample::ScopeGuard closeInterface([&] { sample::reportCleanupFailure(api.ifClose(interfaceHandle), "IFClose"); });

    char deviceId[256] = "";
    std::size_t deviceIdSize = sizeof(deviceId);
    sample::checkGc(api.ifGetDeviceID(interfaceHandle, 0, deviceId, &deviceIdSize), "IFGetDeviceID");
    std::cout << "Opening device " << deviceId << "\n";

    GenTL::DEV_HANDLE device = nullptr;
    sample::checkGc(api.ifOpenDevice(interfaceHandle, deviceId, GenTL::DEVICE_ACCESS_EXCLUSIVE, &device),
                    "IFOpenDevice");
    sample::ScopeGuard closeDevice([&] { sample::reportCleanupFailure(api.devClose(device), "DevClose"); });

    GenTL::PORT_HANDLE port = nullptr;
    sample::checkGc(api.devGetPort(device, &port), "DevGetPort");

    // The device describes its features in a GenICam XML file. GenApi reads
    // it into a node map, which turns feature names into the register accesses
    // this particular camera and producer need.
    sample::GenTLPort genApiPort(api, port);
    GenApi::CNodeMapRef nodeMap;
    const std::string xmlUrl = sample::loadDeviceNodeMap(api, genApiPort, port, nodeMap);
    std::cout << "GenICam XML " << xmlUrl << "\n";

    selectMono8(nodeMap);
    requireFeature<GenApi::CFloatPtr>(nodeMap, "ExposureTime")->SetValue(exposureUs);

    // Read after the settings above, which can change the payload size.
    const std::int64_t width = requireFeature<GenApi::CIntegerPtr>(nodeMap, "Width")->GetValue();
    const std::int64_t height = requireFeature<GenApi::CIntegerPtr>(nodeMap, "Height")->GetValue();
    const std::int64_t payloadSize = requireFeature<GenApi::CIntegerPtr>(nodeMap, "PayloadSize")->GetValue();
    GenApi::CEnumerationPtr pixelFormat = nodeMap._GetNode("PixelFormat");
    const std::string pixelFormatName =
        GenApi::IsReadable(pixelFormat) ? std::string(pixelFormat->ToString().c_str()) : std::string("unknown");
    std::cout << "Resolution " << width << "x" << height << ", pixel format " << pixelFormatName << ", payload "
              << payloadSize << " bytes\n";

    // The sample saves 8-bit monochrome TIFFs: one byte per pixel.
    if (width <= 0 || height <= 0 || payloadSize < width * height ||
        (pixelFormatName != "Mono8" && pixelFormatName != "unknown"))
    {
        std::cerr << "Error: the sample saves Mono8 images, but the camera device delivers " << pixelFormatName
                  << " at " << width << "x" << height << "\n";
        return EXIT_FAILURE;
    }
    const std::size_t bufferSize = static_cast<std::size_t>(payloadSize);

    char streamId[256] = "";
    std::size_t streamIdSize = sizeof(streamId);
    sample::checkGc(api.devGetDataStreamID(device, 0, streamId, &streamIdSize), "DevGetDataStreamID");
    GenTL::DS_HANDLE stream = nullptr;
    sample::checkGc(api.devOpenDataStream(device, streamId, &stream), "DevOpenDataStream");
    sample::ScopeGuard closeStream([&] { sample::reportCleanupFailure(api.dsClose(stream), "DSClose"); });

    // Each buffer is over-allocated so std::align can place a 4 KiB-aligned
    // payload inside it; the transport layer requires aligned memory.
    std::vector<std::vector<std::uint8_t>> storage(bufferCount);
    std::vector<GenTL::BUFFER_HANDLE> buffers;
    sample::ScopeGuard revokeBuffers([&] {
        sample::reportCleanupFailure(api.dsFlushQueue(stream, GenTL::ACQ_QUEUE_ALL_DISCARD), "DSFlushQueue");
        for (GenTL::BUFFER_HANDLE buffer : buffers)
            sample::reportCleanupFailure(api.dsRevokeBuffer(stream, buffer, nullptr, nullptr), "DSRevokeBuffer");
    });
    for (auto& bytes : storage)
    {
        bytes.resize(bufferSize + bufferAlignment);
        void* p_aligned = bytes.data();
        std::size_t space = bytes.size();
        if (std::align(bufferAlignment, bufferSize, p_aligned, space) == nullptr)
            throw std::runtime_error("could not align a buffer to " + std::to_string(bufferAlignment) + " bytes");

        GenTL::BUFFER_HANDLE buffer = nullptr;
        sample::checkGc(api.dsAnnounceBuffer(stream, p_aligned, bufferSize, nullptr, &buffer), "DSAnnounceBuffer");
        buffers.push_back(buffer);
        sample::checkGc(api.dsQueueBuffer(stream, buffer), "DSQueueBuffer");
    }

    GenTL::EVENT_HANDLE newBufferEvent = nullptr;
    sample::checkGc(api.gcRegisterEvent(stream, GenTL::EVENT_NEW_BUFFER, &newBufferEvent), "GCRegisterEvent");
    sample::ScopeGuard unregisterEvent([&] {
        sample::reportCleanupFailure(api.gcUnregisterEvent(stream, GenTL::EVENT_NEW_BUFFER), "GCUnregisterEvent");
    });

    // SFNC: lock the transport-layer parameters (such as PayloadSize) while
    // the stream runs. Devices without TLParamsLocked need no lock.
    const bool isLocked = setIntegerIfWritable(nodeMap, "TLParamsLocked", 1);
    sample::ScopeGuard unlockParameters([&] {
        if (!isLocked)
            return;
        try
        {
            setIntegerIfWritable(nodeMap, "TLParamsLocked", 0);
        }
        catch (const GenICam::GenericException& error)
        {
            std::cerr << "Warning: TLParamsLocked = 0 failed: " << error.GetDescription() << "\n";
        }
    });

    sample::checkGc(api.dsStartAcquisition(stream, GenTL::ACQ_START_FLAGS_DEFAULT, GENTL_INFINITE),
                    "DSStartAcquisition");
    sample::ScopeGuard stopAcquisition([&] {
        // Runs from a destructor, so a failure is reported rather than thrown.
        try
        {
            executeIfAvailable(nodeMap, "AcquisitionStop");
        }
        catch (const GenICam::GenericException& error)
        {
            std::cerr << "Warning: AcquisitionStop failed: " << error.GetDescription() << "\n";
        }
        sample::reportCleanupFailure(api.dsStopAcquisition(stream, GenTL::ACQ_STOP_FLAGS_DEFAULT), "DSStopAcquisition");
    });
    if (!executeIfAvailable(nodeMap, "AcquisitionStart"))
        std::cout << "AcquisitionStart is not available; the producer starts the camera with the stream\n";

    std::error_code directoryError;
    fs::create_directories(options.outputDir, directoryError);
    if (directoryError)
    {
        std::cerr << "Error: cannot create " << options.outputDir << ": " << directoryError.message() << "\n";
        return EXIT_FAILURE;
    }

    std::cout << "Acquiring " << frameCount << " images\n";
    int savedCount = 0;
    for (int i = 0; i < frameCount; ++i)
    {
        GenTL::EVENT_NEW_BUFFER_DATA eventData{};
        std::size_t eventSize = sizeof(eventData);
        const GenTL::GC_ERROR eventStatus = api.eventGetData(newBufferEvent, &eventData, &eventSize, frameTimeoutMs);
        if (eventStatus != GenTL::GC_ERR_SUCCESS)
        {
            std::cerr << "Error: no image " << i + 1 << " from the camera (GenTL error " << eventStatus << ")\n";
            continue;
        }

        void* p_data = nullptr;
        GenTL::INFO_DATATYPE type = GenTL::INFO_DATATYPE_PTR;
        std::size_t infoSize = sizeof(p_data);
        sample::checkGc(api.dsGetBufferInfo(stream, eventData.BufferHandle, GenTL::BUFFER_INFO_BASE, &type, &p_data,
                                            &infoSize),
                        "DSGetBufferInfo");

        char fileName[32];
        std::snprintf(fileName, sizeof(fileName), "image_%02d.tiff", i);
        const fs::path filePath = options.outputDir / fileName;
        sample::writeMono8Tiff(filePath.string(), static_cast<const std::uint8_t*>(p_data),
                               static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height));
        std::cout << "Saved " << filePath.string() << "\n";
        ++savedCount;

        sample::checkGc(api.dsQueueBuffer(stream, eventData.BufferHandle), "DSQueueBuffer");
    }

    if (savedCount != frameCount)
    {
        std::cerr << "Error: saved " << savedCount << " of " << frameCount << " images\n";
        return EXIT_FAILURE;
    }
    std::cout << "Done\n";
    return EXIT_SUCCESS;
}

int main(int argc, char* argv[])
{
    bool isHelpRequested = false;
    const std::optional<Options> options = parseArguments(argc, argv, isHelpRequested);
    if (!options)
    {
        printUsage(argv[0]);
        return isHelpRequested ? EXIT_SUCCESS : EXIT_FAILURE;
    }

    try
    {
        return run(*options);
    }
    catch (const GenICam::GenericException& error)
    {
        // GenApi reports feature access errors this way, not as std::exception.
        std::cerr << "Error: " << error.GetDescription() << "\n";
        return EXIT_FAILURE;
    }
    catch (const std::exception& error)
    {
        std::cerr << "Error: " << error.what() << "\n";
        return EXIT_FAILURE;
    }
}
