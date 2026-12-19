#ifndef NPSAT_ICHNOS_OUTPUT_H
#define NPSAT_ICHNOS_OUTPUT_H

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <thread>
#include <type_traits>
#include <vector>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

// The wire protocol is the v2 NPSIVL1/NPSIGR1 protocol consumed by Redist.
// This module is deliberately independent of the finite-element solver: the
// exporter supplies physical records, and this layer only writes/verifies them.
namespace npsat_ichnos {

struct VelocityRecord {
    std::string cell_id;
    double point[3] = {0,0,0};
    double velocity[3] = {0,0,0};
    double diameter = 0;
    double ratio = 0;
};

struct GraphRecord {
    std::string cell_id;
    double center[3] = {0,0,0};
    std::vector<std::string> neighbors;
};

// Walk exactly the same fields for serialization and readback. The latter
// compares every byte with the expected record, including the header, string
// lengths, IDs and floating-point values; it never allocates from file counts.
// v2 writes native POD bytes on little-endian IEEE-754 x86 systems. We check
// that representation explicitly instead of changing the downstream protocol.
class BinaryTransfer {
public:
    explicit BinaryTransfer(std::ostream &out) : output(&out) {}
    explicit BinaryTransfer(std::istream &in) : input(&in) {}

    bool bytes(const char *data, std::size_t count) {
        if (output) {
            output->write(data, static_cast<std::streamsize>(count));
            return output->good();
        }
        // Compare in bounded chunks, even if a future CellId becomes long.
        char buffer[256];
        while (count) {
            const std::size_t n = std::min(count, sizeof(buffer));
            input->read(buffer, static_cast<std::streamsize>(n));
            if (!input->good() || std::memcmp(buffer, data, n) != 0) return false;
            data += n;
            count -= n;
        }
        return true;
    }

    template<class T>
    bool pod(const T &value) {
        static_assert(std::is_trivially_copyable<T>::value, "POD only");
        return bytes(reinterpret_cast<const char*>(&value), sizeof(T));
    }

    bool string(const std::string &value) {
        if (value.size() > std::numeric_limits<std::uint32_t>::max()) return false;
        const std::uint32_t length = static_cast<std::uint32_t>(value.size());
        return pod(length) && bytes(value.data(), length);
    }

private:
    std::ostream *output = nullptr;
    std::istream *input = nullptr;
};

inline bool supported_binary_representation()
{
    const std::uint32_t one = 1;
    return sizeof(double) == 8 && std::numeric_limits<double>::is_iec559 &&
           *reinterpret_cast<const unsigned char*>(&one) == 1;
}

// Exact v2 velocity header: magic, six uint32 fields, two uint64 counts.
// A point is XYZ, Darcy vx/vy/vz, uint32 rank, diameter, ratio, CellId.
inline bool transfer_velocity(BinaryTransfer &io,
    const std::vector<VelocityRecord> &records, const std::uint64_t cells,
    const std::uint32_t rank, const std::uint32_t ranks,
    const std::uint32_t points, const std::uint32_t mode)
{
    const char magic[8] = {'N','P','S','I','V','L','1','\0'};
    const std::uint32_t version = 1, dimension = 3;
    const std::uint64_t count = records.size();
    if (!(io.bytes(magic,8) && io.pod(version) && io.pod(dimension) &&
          io.pod(rank) && io.pod(ranks) && io.pod(points) && io.pod(mode) &&
          io.pod(cells) && io.pod(count))) return false;
    for (const auto &rec : records) {
        for (double coordinate : rec.point)
            if (!io.pod(coordinate)) return false;
        for (double component : rec.velocity)
            if (!io.pod(component)) return false;
        if (!(io.pod(rank) && io.pod(rec.diameter) && io.pod(rec.ratio) &&
              io.string(rec.cell_id))) return false;
    }
    return true;
}

// Exact v2 graph header: magic, four uint32 fields, uint64 cell count.
// Each record is center XYZ, uint32 neighbor count, then IDs as length-prefixed
// byte strings. Neighbors are sorted and may belong to another MPI rank.
inline bool transfer_graph(BinaryTransfer &io,
    const std::vector<GraphRecord> &records, const std::uint32_t rank,
    const std::uint32_t ranks)
{
    const char magic[8] = {'N','P','S','I','G','R','1','\0'};
    const std::uint32_t version = 1, dimension = 3;
    const std::uint64_t count = records.size();
    if (!(io.bytes(magic,8) && io.pod(version) && io.pod(dimension) &&
          io.pod(rank) && io.pod(ranks) && io.pod(count))) return false;
    for (const auto &rec : records) {
        if (rec.neighbors.size() > std::numeric_limits<std::uint32_t>::max()) return false;
        const std::uint32_t neighbors = static_cast<std::uint32_t>(rec.neighbors.size());
        for (double coordinate : rec.center)
            if (!io.pod(coordinate)) return false;
        if (!(io.pod(neighbors) && io.string(rec.cell_id))) return false;
        for (const auto &neighbor : rec.neighbors)
            if (!io.string(neighbor)) return false;
    }
    return true;
}

inline std::string velocity_line(const VelocityRecord &rec, unsigned int rank)
{
    std::ostringstream line;
    line << std::scientific << std::setprecision(16)
         << rec.point[0] << ' ' << rec.point[1] << ' ' << rec.point[2] << ' '
         << rec.velocity[0] << ' ' << rec.velocity[1] << ' ' << rec.velocity[2]
         << ' ' << rank << ' ' << rec.diameter << ' ' << rec.ratio << ' ' << rec.cell_id;
    return line.str();
}

inline std::string graph_line(const GraphRecord &rec)
{
    std::ostringstream line;
    line << std::scientific << std::setprecision(16)
         << rec.center[0] << ' ' << rec.center[1] << ' ' << rec.center[2]
         << ' ' << rec.neighbors.size() << ' ' << rec.cell_id;
    for (const auto &neighbor : rec.neighbors) line << ' ' << neighbor;
    return line.str();
}

// Verify exact EOF as well as payload. A truncated file or extra bytes fail
// verification even if all preceding records were correct.
inline bool binary_eof(std::istream &in) {
    char extra;
    in.read(&extra,1);
    return in.eof() && !in.bad() && in.gcount() == 0;
}

// Include the specific failed operation and path in the retry diagnostic.
inline bool io_failure(const std::string &filename, const char *operation)
{
    const int error=errno;
    std::cerr << "Ichnos " << operation << " failed for " << filename;
    if (error) std::cerr << ": " << std::strerror(error);
    std::cerr << std::endl;
    return false;
}

// Only unlink a temporary file. In particular, never remove an existing
// directory that happens to obstruct the temporary filename.
inline void remove_temporary_file(const std::string &filename)
{
#ifdef _WIN32
    ::_unlink(filename.c_str());
#else
    ::unlink(filename.c_str());
#endif
}

template<class Transfer>
bool verify_binary(const std::string &filename, const Transfer &transfer)
{
    errno=0;
    std::ifstream in(filename.c_str(), std::ios::binary);
    if (!in.good()) return io_failure(filename,"binary reopen");
    BinaryTransfer io(static_cast<std::istream&>(in));
    if (!transfer(io) || !binary_eof(in)) return io_failure(filename,"binary readback");
    return true;
}

template<class Transfer>
bool write_binary(const std::string &filename, const Transfer &transfer)
{
    errno=0;
    std::ofstream out(filename.c_str(), std::ios::binary | std::ios::trunc);
    if (!out.good()) return io_failure(filename,"binary open");
    BinaryTransfer io(static_cast<std::ostream&>(out));
    if (!transfer(io)) return io_failure(filename,"binary write");
    out.flush();
    const bool success = out.good();
    out.close();
    if (!success || !out.good()) return io_failure(filename,"binary flush/close");
    return verify_binary(filename, transfer);
}

template<class Record, class Line>
bool write_ascii(const std::string &filename,
                 const std::vector<Record> &records, const Line &line)
{
    errno=0;
    std::ofstream out(filename.c_str(), std::ios::trunc);
    if (!out.good()) return io_failure(filename,"ASCII open");
    for (const auto &rec : records) out << line(rec) << '\n';
    out.flush();
    const bool success = out.good();
    out.close();
    if (!success || !out.good()) return io_failure(filename,"ASCII flush/close");

    errno=0;
    std::ifstream in(filename.c_str());
    if (!in.good()) return io_failure(filename,"ASCII reopen");
    std::string read;
    for (const auto &rec : records)
        if (!std::getline(in,read) || read != line(rec))
            return io_failure(filename,"ASCII readback");
    if (std::getline(in,read) || !in.eof() || in.bad())
        return io_failure(filename,"ASCII EOF check");
    return true;
}

} // namespace npsat_ichnos

#endif
