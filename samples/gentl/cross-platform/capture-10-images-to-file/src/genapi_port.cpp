#include <algorithm>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include <GenApi/GenApi.h>

#include <GenTL_v1_5.h>

#include "genapi_port.h"
#include "gentl_producer.h"

namespace sample
{

namespace
{

std::string toLower(std::string text)
{
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char character) { return static_cast<char>(std::tolower(character)); });
    return text;
}

bool startsWithNoCase(const std::string& text, const std::string& prefix)
{
    return toLower(text.substr(0, prefix.size())) == prefix;
}

bool hasZipSignature(const std::vector<char>& data)
{
    return data.size() >= 4 && data[0] == 'P' && data[1] == 'K' && data[2] == '\x03' && data[3] == '\x04';
}

// Decodes %XX escapes, which a File: URL uses for spaces and similar.
std::string percentDecode(const std::string& text)
{
    std::string decoded;
    for (std::size_t i = 0; i < text.size(); ++i)
    {
        if (text[i] == '%' && i + 2 < text.size() && std::isxdigit(static_cast<unsigned char>(text[i + 1])) &&
            std::isxdigit(static_cast<unsigned char>(text[i + 2])))
        {
            decoded += static_cast<char>(std::stoi(text.substr(i + 1, 2), nullptr, 16));
            i += 2;
        }
        else
            decoded += text[i];
    }
    return decoded;
}

std::string portUrl(const GenTLApi& api, GenTL::PORT_HANDLE port)
{
    std::uint32_t urlCount = 0;
    checkGc(api.gcGetNumPortURLs(port, &urlCount), "GCGetNumPortURLs");
    if (urlCount == 0)
        throw std::runtime_error("the camera device reports no GenICam XML location");

    // The first call returns the size, the second the URL.
    GenTL::INFO_DATATYPE type = GenTL::INFO_DATATYPE_UNKNOWN;
    std::size_t size = 0;
    checkGc(api.gcGetPortURLInfo(port, 0, GenTL::URL_INFO_URL, &type, nullptr, &size), "GCGetPortURLInfo");
    std::vector<char> url(size + 1, '\0');
    checkGc(api.gcGetPortURLInfo(port, 0, GenTL::URL_INFO_URL, &type, url.data(), &size), "GCGetPortURLInfo");
    return std::string(url.data());
}

// The name the XML gives the port node that GenApi must connect to. A camera
// port is called "Device" by convention, which is used if the producer does
// not report a name.
std::string portName(const GenTLApi& api, GenTL::PORT_HANDLE port)
{
    GenTL::INFO_DATATYPE type = GenTL::INFO_DATATYPE_UNKNOWN;
    std::size_t size = 0;
    if (api.gcGetPortInfo(port, GenTL::PORT_INFO_PORTNAME, &type, nullptr, &size) != GenTL::GC_ERR_SUCCESS ||
        size == 0)
        return "Device";
    std::vector<char> name(size + 1, '\0');
    checkGc(api.gcGetPortInfo(port, GenTL::PORT_INFO_PORTNAME, &type, name.data(), &size), "GCGetPortInfo");
    return name[0] != '\0' ? std::string(name.data()) : std::string("Device");
}

// Local:[///]<file name>;<hex address>;<hex length>[?SchemaVersion=...]
// The XML sits in the device's own register map.
std::vector<char> readLocalXml(const GenTLApi& api, GenTL::PORT_HANDLE port, const std::string& location,
                               std::string& fileName)
{
    std::string rest = location.substr(location.find(':') + 1);
    rest = rest.substr(0, rest.find('?'));
    rest.erase(0, rest.find_first_not_of('/'));

    const std::size_t firstSeparator = rest.find(';');
    const std::size_t secondSeparator =
        firstSeparator == std::string::npos ? std::string::npos : rest.find(';', firstSeparator + 1);
    if (secondSeparator == std::string::npos)
        throw std::runtime_error("cannot parse the GenICam XML URL '" + location + "'");

    fileName = rest.substr(0, firstSeparator);
    const std::uint64_t address = std::stoull(rest.substr(firstSeparator + 1, secondSeparator - firstSeparator - 1),
                                              nullptr, 16);
    const std::uint64_t length = std::stoull(rest.substr(secondSeparator + 1), nullptr, 16);
    if (length == 0)
        throw std::runtime_error("the GenICam XML URL '" + location + "' names an empty file");

    // One read of the whole file from its start address: the XIMEA producers
    // answer a shorter read with GC_ERR_BUFFER_TOO_SMALL and a read at an
    // offset inside the file with GC_ERR_INVALID_ADDRESS.
    std::vector<char> data(static_cast<std::size_t>(length));
    std::size_t size = data.size();
    checkGc(api.gcReadPort(port, address, data.data(), &size), "GCReadPort(XML)");
    data.resize(size);
    return data;
}

// File:[///]<path>[?SchemaVersion=...]
// The XML is a file on this computer, installed with the producer.
std::vector<char> readFileXml(const std::string& location, std::string& fileName)
{
    std::string path = location.substr(location.find(':') + 1);
    path = percentDecode(path.substr(0, path.find('?')));
#ifdef _WIN32
    // file:///C:/dir/file.xml names C:/dir/file.xml
    path.erase(0, path.find_first_not_of('/'));
#else
    // file:///dir/file.xml names /dir/file.xml
    if (path.rfind("//", 0) == 0)
        path.erase(0, 2);
#endif
    fileName = path;

    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("cannot open the GenICam XML file '" + path + "'");
    return std::vector<char>(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

} // namespace

GenTLPort::GenTLPort(const GenTLApi& api, GenTL::PORT_HANDLE port) : m_api(api), m_port(port)
{
}

GenApi::EAccessMode GenTLPort::GetAccessMode() const
{
    return GenApi::RW;
}

// GenApi expects port failures as GenICam exceptions; they reach main() with
// the feature that caused them.
void GenTLPort::Read(void* p_buffer, int64_t address, int64_t length)
{
    std::size_t size = static_cast<std::size_t>(length);
    const GenTL::GC_ERROR status = m_api.gcReadPort(m_port, static_cast<std::uint64_t>(address), p_buffer, &size);
    if (status != GenTL::GC_ERR_SUCCESS)
        throw RUNTIME_EXCEPTION("GCReadPort at 0x%llx failed with GenTL error %d",
                                static_cast<unsigned long long>(address), static_cast<int>(status));
}

void GenTLPort::Write(const void* p_buffer, int64_t address, int64_t length)
{
    std::size_t size = static_cast<std::size_t>(length);
    const GenTL::GC_ERROR status = m_api.gcWritePort(m_port, static_cast<std::uint64_t>(address), p_buffer, &size);
    if (status != GenTL::GC_ERR_SUCCESS)
        throw RUNTIME_EXCEPTION("GCWritePort at 0x%llx failed with GenTL error %d",
                                static_cast<unsigned long long>(address), static_cast<int>(status));
}

std::string loadDeviceNodeMap(const GenTLApi& api, GenTLPort& port, GenTL::PORT_HANDLE portHandle,
                              GenApi::CNodeMapRef& nodeMap)
{
    const std::string url = portUrl(api, portHandle);

    std::string fileName;
    std::vector<char> data;
    if (startsWithNoCase(url, "local:"))
        data = readLocalXml(api, portHandle, url, fileName);
    else if (startsWithNoCase(url, "file:"))
        data = readFileXml(url, fileName);
    else
        throw std::runtime_error("the GenICam XML URL '" + url +
                                 "' uses a scheme this sample does not read; it reads Local: and File: URLs");

    // Devices usually store the XML zipped to save register space.
    const std::string lowerName = toLower(fileName);
    const bool isZip =
        hasZipSignature(data) || (lowerName.size() >= 4 && lowerName.compare(lowerName.size() - 4, 4, ".zip") == 0);
    if (isZip)
        nodeMap._LoadXMLFromZIPData(data.data(), data.size());
    else
    {
        // The register area may be padded with zero bytes after the XML text.
        data.push_back('\0');
        nodeMap._LoadXMLFromString(GenICam::gcstring(data.data()));
    }

    const std::string name = portName(api, portHandle);
    if (!nodeMap._Connect(&port, name.c_str()))
        throw std::runtime_error("the GenICam XML has no port named '" + name + "' to connect to");
    return url;
}

} // namespace sample
