#pragma once

#include <cstdint>
#include <string>

#include <GenApi/GenApi.h>

#include <GenTL_v1_5.h>

#include "gentl_producer.h"

namespace sample
{

// Connects a GenApi node map to a GenTL port. Every register access GenApi
// makes to read or write a feature becomes a GCReadPort / GCWritePort call on
// the producer, so the sample never needs to know a register address.
class GenTLPort : public GenApi::CPortImpl
{
public:
    GenTLPort(const GenTLApi& api, GenTL::PORT_HANDLE port);

    GenApi::EAccessMode GetAccessMode() const override;
    void Read(void* p_buffer, int64_t address, int64_t length) override;
    void Write(const void* p_buffer, int64_t address, int64_t length) override;

private:
    const GenTLApi& m_api;
    GenTL::PORT_HANDLE m_port;
};

// Reads the GenICam XML that the port's first URL names, loads it into
// nodeMap and connects nodeMap to port. Returns that URL.
std::string loadDeviceNodeMap(const GenTLApi& api, GenTLPort& port, GenTL::PORT_HANDLE portHandle,
                              GenApi::CNodeMapRef& nodeMap);

} // namespace sample
