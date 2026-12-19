#ifndef NPSAT_ICHNOS_EXPORT_H
#define NPSAT_ICHNOS_EXPORT_H

#include "ichnos_output.h"
#include <unordered_map>

// Included after the NPSAT declaration. Evaluate the tracking velocity
// from the final FEM head solution, then write the v2-compatible records.
template <int dim>
void NPSAT<dim>::save_ichnos_data(const ConductivityFunction<dim> &conductivity)
{
    using namespace npsat_ichnos;
    const IchnosExportOptions &options = AQProps.ichnos;
    AssertThrow(dim == 3, ExcMessage("Ichnos export requires a 3D mesh."));
    const bool ascii = options.format == "ascii" || options.format == "both";
    const bool binary = options.format == "binary" || options.format == "both";
    AssertThrow(!binary || supported_binary_representation(),
                ExcMessage("Ichnos binary requires little-endian IEEE-754 doubles."));
    const unsigned int n_proc = Utilities::MPI::n_mpi_processes(mpi_communicator);
    const unsigned int nv = GeometryInfo<dim>::vertices_per_cell;
    using Cell = typename DoFHandler<dim>::active_cell_iterator;

    // Build the same CellId-sorted owned records and vertex-sharing graph as
    // v2. Ghost cells contribute cross-rank neighbor IDs; artificial cells
    // cannot supply reliable geometry and are excluded.
    std::vector<Cell> owned;
    std::unordered_map<unsigned int,std::vector<std::string>> at_vertex;
    for (const auto &cell : dof_handler.active_cell_iterators()) {
        if (cell->is_artificial()) continue;
        if (cell->is_locally_owned()) owned.push_back(cell);
        if (options.write_graph)
            for (unsigned int v=0; v<nv; ++v)
                at_vertex[cell->vertex_index(v)].push_back(cell->id().to_string());
    }
    std::sort(owned.begin(),owned.end(),[](const Cell &a,const Cell &b) {
        return a->id().to_string() < b->id().to_string();
    });

    std::vector<GraphRecord> graph;
    std::vector<VelocityRecord> velocity;
    if (options.write_graph) graph.reserve(owned.size());
    AssertThrow(owned.size() <= velocity.max_size()/options.points_per_cell,
                ExcMessage("Ichnos velocity record count overflow."));
    velocity.reserve(owned.size()*options.points_per_cell);

    // Use the physical Q1 head gradient at each sampling point, as in
    // the original v1 velocity-cloud exporter. FEValues maps the reference
    // Gauss points and gradients to the final physical mesh, including any
    // unconfined elevation movement. Each cell has its own gradient.
    // The v2-compatible option counts points: order one gives 1^3 point,
    // and order two gives 2^3 points. Evaluate K at the same locations.
    const QGauss<dim> samples(options.points_per_cell == 1 ? 1 : 2);
    FEValues<dim> head_points(fe,samples,update_gradients | update_quadrature_points);
    std::vector<Tensor<1,dim>> gradients(samples.size());
    std::vector<Tensor<2,dim>> conductivities(samples.size());

    for (const auto &cell : owned) {
        const std::string id = cell->id().to_string();
        if (options.write_graph) {
            GraphRecord rec;
            rec.cell_id=id;
            for (unsigned int d=0; d<dim; ++d) rec.center[d]=cell->center()[d];
            std::set<std::string> neighbors;
            for (unsigned int v=0; v<nv; ++v)
                for (const auto &neighbor : at_vertex.at(cell->vertex_index(v)))
                    if (neighbor!=id) neighbors.insert(neighbor);
            rec.neighbors.assign(neighbors.begin(),neighbors.end());
            graph.push_back(std::move(rec));
        }

        const auto bounds=cell->bounding_box().get_boundary_points();
        const double diameter=std::max(bounds.second[0]-bounds.first[0],bounds.second[1]-bounds.first[1]);
        const double height=bounds.second[dim-1]-bounds.first[dim-1];
        AssertThrow(diameter>0 && height>0,ExcMessage("Invalid Ichnos cell dimensions."));
        // Darcy velocity in model length/time units, with the original
        // FEM formula -K grad(h). Ichnos applies porosity and unit conversion.
        head_points.reinit(cell);
        head_points.get_function_gradients(locally_relevant_solution,gradients);
        conductivity.value_list(head_points.get_quadrature_points(),conductivities);
        for (unsigned int q=0; q<samples.size(); ++q) {
            VelocityRecord rec;
            rec.cell_id=id; rec.diameter=diameter; rec.ratio=diameter/height;
            const Tensor<1,dim> darcy = -1.0*(conductivities[q]*gradients[q]);
            for (unsigned int d=0; d<dim; ++d) {
                rec.point[d]=head_points.quadrature_point(q)[d];
                rec.velocity[d]=darcy[d];
                AssertThrow(std::isfinite(rec.point[d]) && std::isfinite(rec.velocity[d]),
                            ExcMessage("Nonfinite Ichnos velocity or coordinates."));
            }
            velocity.push_back(std::move(rec));
        }
    }

    const std::string base=AQProps.Dirs.output+AQProps.sim_prefix+"_4redist_"+Utilities::int_to_string(my_rank,4);
    const auto vel_binary = [&](BinaryTransfer &io) {
        return transfer_velocity(io,velocity,owned.size(),my_rank,n_proc,
                                 options.points_per_cell,0u); // Reserved v2 face-mode field.
    };
    const auto grph_binary = [&](BinaryTransfer &io) {
        return transfer_graph(io,graph,my_rank,n_proc);
    };
    const auto vel_ascii = [&](const VelocityRecord &rec) { return velocity_line(rec,my_rank); };

    // Write temporary rank pieces, close and reload them, then publish the
    // v2 filenames by rename. The old file survives a failed write/readback.
    // All formats in a batch must succeed before the next rank group writes.
    const auto write_attempt = [&]() {
        std::vector<std::string> names;
        bool ok=true;
        if (ascii) {
            names.push_back(base+".vel");
            ok=write_ascii(names.back()+".part",velocity,vel_ascii);
            if (ok && options.write_graph) {
                names.push_back(base+".grph");
                ok=write_ascii(names.back()+".part",graph,graph_line);
            }
        }
        if (ok && binary) {
            names.push_back(base+".vel.bin");
            ok=write_binary(names.back()+".part",vel_binary);
            if (ok && options.write_graph) {
                names.push_back(base+".grph.bin");
                ok=write_binary(names.back()+".part",grph_binary);
            }
        }
        if (ok)
            for (const auto &name : names)
                if (std::rename((name+".part").c_str(),name.c_str()) != 0) {
                    std::cerr << "Rank " << my_rank << " cannot publish " << name
                              << ": " << std::strerror(errno) << std::endl;
                    ok=false;
                    break;
                }
        if (!ok) {
            std::cerr << "Rank " << my_rank << " Ichnos write/readback failed for " << base << std::endl;
            for (const auto &name : names) remove_temporary_file(name+".part");
        }
        return ok;
    };

    pcout << "Writing and verifying redist/Ichnos " << options.format
          << " files, " << options.points_per_cell << " Gauss point(s) per cell (direct FEM gradients)." << std::endl;
    // The rank groups and retry count are collective. Even ranks outside the
    // current group join the failure reduction, avoiding deadlock on I/O errors.
    const unsigned int batch_size=std::min(n_proc,options.batch_size);
    for (unsigned int first=0; first<n_proc; first+=batch_size) {
        const bool active=my_rank>=first && my_rank<std::min(n_proc,first+batch_size);
        bool verified=false;
        for (unsigned int attempt=1; attempt<=options.max_attempts; ++attempt) {
            const int failed=(active && !write_attempt()) ? 1 : 0;
            verified=Utilities::MPI::max(failed,mpi_communicator)==0;
            if (verified) {
                if (active) std::cout << "Ichnos rank " << my_rank << " wrote and verified "
                                      << velocity.size() << " velocity records after "
                                      << attempt << " attempt(s)." << std::endl;
                break;
            }
            if (attempt<options.max_attempts) {
                pcout << "Redist/Ichnos batch starting rank " << first
                      << " failed write verification on attempt " << attempt
                      << " of " << options.max_attempts << "; waiting "
                      << options.retry_delay_seconds << " second(s) before rewriting." << std::endl;
                std::this_thread::sleep_for(std::chrono::seconds(options.retry_delay_seconds));
            }
        }
        AssertThrow(verified,ExcMessage("Redist/Ichnos file verification failed after "+
                              std::to_string(options.max_attempts)+" attempts."));
        MPI_Barrier(mpi_communicator);
    }
}

#endif
