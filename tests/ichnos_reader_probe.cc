// Optional integration probe against the real, unmodified Ichnos headers.
// Build with -I/path/to/ichnos_code -D_USEHF=0 and the Ichnos dependencies.
#include <boost/mpi.hpp>
#include "ichnos_options.h"
#include "ichnos_utils.h"

ICHNOS::SingletonGenerator* ICHNOS::SingletonGenerator::_instance = nullptr;

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    const int rank=std::stoi(argv[3]);
    ICHNOS::READ::RedistributedVelocityHeader header;
    std::vector<ICHNOS::READ::RedistributedVelocityRecord> records;
    if (!ICHNOS::READ::readRedistributedVelocityBinary(argv[1],rank,header,records)) return 3;
    ICHNOS::CellGraph graph;
    if (!graph.readGraphFile(argv[2],rank,records.size())) return 4;
    std::cout << "ICHNOS_READER_OK " << records.size() << std::endl;
    return 0;
}
