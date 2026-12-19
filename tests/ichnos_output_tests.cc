#include "../myheaders/ichnos_output.h"
#include <iostream>
#include <stdexcept>

using namespace npsat_ichnos;
void check(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}

int main(int argc, char **argv) {
    check(argc==2 && supported_binary_representation(), "test setup");
    const std::string file=std::string(argv[1])+".bin";
    VelocityRecord v;
    v.cell_id="1_0:0"; v.point[0]=1; v.point[1]=2; v.point[2]=3;
    v.velocity[2]=-0.001; v.diameter=50; v.ratio=5;
    std::vector<VelocityRecord> velocity(1,v);
    const auto transfer=[&](BinaryTransfer &io) {
        return transfer_velocity(io,velocity,1,0,1,1,0);
    };
    check(write_binary(file,transfer),"initial velocity write/readback");
    // Add a byte, overwrite a header byte and truncate the payload. The
    // exact readback routine must reject every form of corruption.
    { std::ofstream out(file,std::ios::binary|std::ios::app); out.put('x'); }
    check(!verify_binary(file,transfer),"trailing-byte rejection");
    check(write_binary(file,transfer),"rewrite trailing-byte file");
    { std::fstream f(file,std::ios::binary|std::ios::in|std::ios::out);
      f.seekp(8); f.put(2); }
    check(!verify_binary(file,transfer),"version rejection");
    check(write_binary(file,transfer),"rewrite header");
    { std::ofstream out(file,std::ios::binary|std::ios::trunc); out.write("NPSI",4); }
    check(!verify_binary(file,transfer),"truncation rejection");
    check(write_binary(file,transfer),"rewrite truncated file");
    { std::fstream f(file,std::ios::binary|std::ios::in|std::ios::out);
      f.seekp(48); f.put(1); }
    check(!verify_binary(file,transfer),"payload rejection");
    check(write_binary(file,transfer),"rewrite payload");

    GraphRecord g; g.cell_id=v.cell_id; g.center[0]=1;
    g.neighbors.push_back("2_0:0");
    std::vector<GraphRecord> graph(1,g);
    const auto graph_transfer=[&](BinaryTransfer &io) { return transfer_graph(io,graph,0,1); };
    check(write_binary(file,graph_transfer),"graph write/readback");
    { std::fstream f(file,std::ios::binary|std::ios::in|std::ios::out);
      f.seekp(-1,std::ios::end); f.put('9'); }
    check(!verify_binary(file,graph_transfer),"graph ID rejection");
    check(write_binary(file,graph_transfer),"rewrite graph");
    std::remove(file.c_str());
    std::cout << "Ichnos readback rejected corrupted records and rewrote them successfully\n";
}
